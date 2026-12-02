# Splitting models over workers, and telling workers what to load

This covers two things:

- How a model is split into **pieces** that run on different workers. This works for both tiers: secret sharing (fast) and CKKS (end-to-end encrypted).
- How workers are **told at run time** which piece of which model to hold, and how that assignment can change while they run.

Sections 1–4 are implemented and tested (`ckks/src/shard.rs`, `ss.rs`, `full.rs`, `channel.rs`, `tests/sharding.rs`).
Section 5 is the plan for the product scheduler.

## 1. What a piece is

- A **piece** is `(model id, layers [start, end))`. `end = num_layers + 1` means the piece also holds the LM head.
- A worker holds exactly one piece at a time.
- The client is the hub of the client-aided protocol. Every round already goes client → workers → client, so splitting by layers adds **no round trips**: round `l` is sent to whichever worker holds layer `l`.
- Workers never talk to each other, so a piece boundary costs nothing extra on the network.

```
                      piece 0: layers 0..13   piece 1: 13..26   piece 2: 26..30 + LM head
party / share 1  ->   worker 1a               worker 1b          worker 1c
party / share 2  ->   worker 2a               worker 2b          worker 2c
party / share 3  ->   worker 3a               worker 3b          worker 3c
party / share 4  ->   worker 4a               worker 4b          worker 4c
```

**Secret-sharing tier**
- Each *party* (one share of every vector) becomes S worker processes, one per piece.
- A round for layer `l` goes to the piece-`l` worker of every party.
- Shamir t-of-n, Freivalds checks, cheater identification and straggler tolerance all work per round, unchanged.

**CKKS tier (E2E encrypted)**
- S servers, each holding one piece.
- They all receive the same *public* rotation keys. No server has a secret.
- A ciphertext for layer `l` goes to the server that holds `l`.

**Balancing**
- `plan_ranges` splits by parameter count. For SmolLM2-135M the LM head is about 8 layers' worth (49152 × 576), so the last piece gets fewer layers.
- `LATENT0_SHARD_PLAN="0:10,10:31"` sets the split manually.

**Fused protocol boundary.** Round B of layer `l` multiplies by layer `l+1`'s `W_qkv`. A piece ending at layer `e` therefore also holds layer `e`'s `W_qkv`, quantised exactly as layer `e`'s owner quantises it. That is about 10% extra memory for one boundary matrix.

## 2. The LOAD message (implemented)

Workers start **empty**. Secret-sharing parties print `ready + identity key` and then wait. CKKS servers prepare the public keys and then wait. Nothing is loaded until the client or scheduler sends:

```
SS party (inside the encrypted link):  u32 LOAD_CMD | u32 len | model id | u32 start | u32 end | u32 flags(fused, i32)
CKKS server:                           u8 2         | u32 len | model id | u32 start | u32 end
reply:                                 load time (SS) / ServerReady {encode_s, rss_bytes, matrices} (CKKS)
```

**What the worker does on LOAD**
1. Validates the model id (`[A-Za-z0-9._/-]`, no `..`, ≤ 200 bytes).
2. **Drops its old piece first**, so peak memory is one piece, not two.
3. Streams only that piece's layers from the memory-mapped safetensors. Layers outside the piece are never read.
4. Replies.

**Changing the assignment**
- A later LOAD replaces the piece. The process does not restart, the encrypted link stays up, and no keys are re-sent.
- `Session::load_pieces(&ranges)` and `generate --reassign "0:4,4:31"` show this mid-generation. `tests/sharding.rs::pieces_can_be_reassigned_mid_session` checks that the output is bit-identical after moving pieces.

**Why the pieces don't weaken security**
- In the secret-sharing tier, a piece holder still sees only its party's shares, and only for its own layers.
- **Every layer's input reveals the prompt.** So the collusion unit is "the workers holding the same layer for t+1 different parties", not "whole parties". Section 5 covers how to keep that unit strong.

## 3. Encrypted links (implemented, on by default)

- Every client ↔ secret-sharing worker link uses **Noise NK** (`Noise_NK_25519_ChaChaPoly_BLAKE2s`, crate `snow`).
  - The worker has a static identity key, which the client pins.
  - The client uses a fresh ephemeral key per session, which gives forward secrecy.
  - Frames are ChaCha20-Poly1305 with per-direction nonce counters. A tampered, replayed, reordered, dropped or reflected frame fails authentication (`channel.rs` tests).
- This closes the "eavesdropper taps every link and adds the shares" gap. `tests/sharding.rs::links_hide_shares_from_eavesdropper` checks that bytes the party decrypted never appear on the wire, with a positive control using plaintext links.
- Overhead: 20 bytes per ≤ 64 KB frame. The CPU cost is negligible compared with the matrix products (benchmarks in `results/sharding.md`).
- CKKS links carry ciphertexts and public keys, which are already encrypted end to end. In production they should still use TLS or Noise for integrity and metadata privacy.
- **Prototype limitation:** the worker announces its key over the same pipe it is spawned on. In the product the key comes from the worker registry (section 5), so a network attacker cannot substitute their own.

## 4. What sharding buys (measured, see `results/sharding.md`)

- **Memory per worker** drops roughly as 1/S. This is what lets consumer machines with 8–16 GB serve 7B+ models.
- **Round trips are unchanged**, as are client bandwidth and the outputs (bit-identical).
- **Latency per token is unchanged** for a single stream. Pieces are visited one after another.
- With many concurrent sessions, **throughput** increases: different pieces work on different users' tokens at the same time, which is pipeline parallelism for free.

## 5. Plan: the scheduler that tells workers what to load

This is not built yet. It is how the LOAD primitive becomes a product.

### 5.1 Worker registry
- A worker enrols with: a Noise static public key (its identity), an operator id, its capacity (RAM/VRAM, measured matmul throughput), network RTT, uptime history and stake.
- The registry signs the record. The client pins the key from the signed record, not from the link.

### 5.2 Placement
- **Input:** demand per model (sessions/s), each piece's size (`item_cost`), and worker capacities.
- **Output:** for each model, `n` replicas (one per secret-sharing party, or a CKKS replica count), each split into S pieces.
- **Collusion constraint (the important one):** for every layer of a session, the workers chosen across parties must come from **distinct operators**. Better still, assign each party wholly to one operator (party A = operator X for all pieces). Then t+1 operators must collude, not t+1 random machines, and the per-request exposure is the single-group figure (§3.4 of PRODUCT_ARCHITECTURE) instead of growing with S.
- **Piece size** comes from the smallest-memory worker class you want to admit: `S = ceil(model_bytes / (worker_bytes × 0.8))`.

### 5.3 Session setup
- The client asks the scheduler for an assignment: n parties × S pieces, each with a worker address, a pinned key and a range.
- The client opens Noise links and sends its shares. Pieces are usually already loaded ("warm"). A cold worker receives LOAD first.

### 5.4 Re-assignment triggers (all use LOAD on a running worker)
- **Worker dies or is identified as a cheater** (Freivalds plus Shamir identification): pick a replacement, LOAD the same piece, and continue. Shamir t-of-n already lets the session continue without it meanwhile. A cheater's operator is excluded and loses stake.
- **Load imbalance:** move layer boundaries (`load_pieces` with new ranges). The test shows the output is unaffected.
- **Demand shift between models:** idle workers drop model A's piece and LOAD a piece of model B.
- **Upgrade or quantisation change:** LOAD with new flags.

### 5.5 Costs and open issues
- **LOAD time** is dominated by reading weights from disk: about 3–6 s per 135M piece on this laptop, and roughly linear in piece size. Workers should cache pieces of popular models on disk, so the scheduler should prefer warm workers. A live session can only use a re-assigned piece after it has loaded, which is another reason Shamir slack (n > t+1) matters.
- **Weight distribution:** pieces come from public model files (HF hub or a CDN with content hashes). The worker verifies the hash, and the client checks with Freivalds that the worker computes with the right weights.
- **Metadata:** a piece holder learns which model is used and when a session reaches its layers. That is timing and length metadata, already listed as leaked.
- **Not implemented:** registry, signed records, operator-disjoint placement, warm caching, and network transport (workers are local processes in this prototype).
