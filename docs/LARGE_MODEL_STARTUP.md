# Startup and verification cost for large, pooled models

The target deployment: several machines over a network or the internet run, together, a
model none of them could hold alone. Each party's share computation is split into **pieces**
(layer ranges) over several worker machines; the trusted client verifies everything. This
note says what each side must do at startup, which costs grow with the model, and how they
are kept off the startup and request paths.

## Who pays for what

| role | holds | per-start cost | per-session cost | grows with |
|---|---|---|---|---|
| worker (one piece) | its piece's shards (content-addressed, digest-checked) | fetch the piece once; map it | compute on shares | piece size |
| trusted client | its own signed registry copy of the whole kernel, plus embeddings and tokenizer | metadata (scales, row norms) | **one fresh Freivalds set** | whole model |

The client's per-session cost is fundamental to verification. Freivalds checks every
outsourced product `y = W·s` through `rᵀy = (rᵀW)·s` with a secret random `r`.
- `v = rᵀW` needs one pass over every weight of the model.
- Only the client may compute it: whoever computes `rᵀW` learns `r` and could help a worker
  cheat undetectably.
- Workers never see `r`. A wrong product is caught with probability ≥ 1 − 1/p (p = 2⁶¹−1).

So verification costs O(model) per set, on the client, and nothing can delegate it. The
design question is only *when* that pass happens.

## Design

1. **Cached client metadata** (`ckks/src/fvpool.rs`).
   - Per-matrix weight scales, per-row scales and row norms are a pure function of the
     signed kernel. They are computed once and stored under
     `<registry>/client-verifier/<key>/meta.json`, where the key is the model digest plus the
     execution-plan digest (directory mode 0700).
   - A restart makes **no pass over the model**.
2. **Persistent, consume-once Freivalds set pool.**
   - Each set is a file (0600) bound to the kernel key. It is claimed by an atomic rename and
     deleted before use. A crash can lose a set but never hand it out twice.
   - The client is READY as soon as one unused set exists on disk.
   - A background pass refills the pool to `LATENT0_FV_POOL` (default 8). One pass makes
     several sets: reading and verifying the model dominates, and each extra set only adds
     its rᵀW products.
3. **First start = one pass.** Metadata and the initial sets are computed in the same
   stream. Before this change the client made three passes.
4. **Verify once, in parallel.** Streamed registry shards are digest-checked once, against
   the signed manifest in `assemble`, with a layer's shards hashed in parallel. Before, each
   was hashed twice on one core.
5. **Workers skip re-hashing unchanged shards.**
   - A verified-file record (inode, length, ctime in ns, digest) lets an unchanged shard be
     mapped without hashing. Any write, chmod, truncation or replacement changes the ctime,
     which forces a re-hash.
   - A freshly downloaded shard is hashed once, while streaming in.
   - Co-located workers fetch each shard once (per-shard lock).
6. **Warm spares.** Claim-time and failure-time spares prefer workers that already hold the
   task's model. A warm spare takes over in seconds; a cold one must first fetch its piece.

Small kernels (≤ 4 GiB, `LATENT0_CLIENT_KERNEL_RESIDENT_MB`) stay resident in the client as
before.

## Measured (this 4-core laptop, Qwen2.5-7B unfused, 14.1 GB kernel)

| client start | before | after |
|---|---:|---:|
| cold: no cache, empty pool | 1562 s (3 passes, double hashing) | **250 s** (1 pass) |
| warm: cached metadata, pooled sets | 498–1562 s | **3.0 s** |
| client RSS after READY | 15.2 GB (resident kernel) | 1.3–1.7 GB |

A background refill of 2 sets took 204 s: read 70 s, parallel verify and assembly 107 s,
rᵀW 26.5 s (about 13 s per set).

## Later measurements (2026-11-20, afternoon)

- **BLAKE3 payload digests.** Hashing alone is ~15× faster per core and ~60× on 4 cores.
  - Registration: 7B registered in 16.5 min, against 31 min with SHA-256 (not a controlled
    comparison).
  - Cold client start: no gain (268 s against 250 s). After the parallel-hashing fix that
    pass is bound by reading 14 GB that registration had just evicted from cache (~110 MB/s)
    and by assembly copies, not by the hash.
  - Workers hash each shard on one thread, so they gain where they hash.
- **Cold piece downloads were bound by fsync,** not by the network or the hash.
  - Measured on this disk: 7 MB shards written at ~2 GB/s without fsync, 13 MB/s with an
    fsync per file, 8 MB/s with a directory fsync as well.
  - The 9-worker 7B cold load took 754 s.
  - Downloads are now made durable with one `syncfs` per job, after which they are recorded as
    verified. A crash before that leaves unrecorded files, which are re-hashed on load.
  - **Hardware incident while measuring this (2026-11-20 08:59–09:04).** During the cold
    9-worker download the SSD (`/dev/sda`) timed out SATA commands. The kernel logged 54 I/O
    errors and "potential data loss" on 4 inodes, all of them Latent0 shared-cache shards
    (`results/piece_runs/q7b-9w-blake3-cold/kernel-disk-errors.log`).
    - `syncfs` returned EIO, the worker refused the job and the request failed closed.
    - No affected shard was recorded as verified, so they are re-hashed on load and
      re-fetched on mismatch.
    - The very slow per-file fsync measured above is probably a symptom of the same disk
      problem. The cold-load speedup is therefore **not measured** on this machine.

## Throughput limit and what comes next

One client can verify about `K / (pass + K·rᵀW)` sessions per unit time. For 7B with K = 8 that
is about 285 s per 8 sessions, roughly 100 sessions per hour of background work. A 70B model
is about 10× that. Ways to raise it, in order of value:

1. **A faster digest.** SHA-256 runs at about 170 MB/s per core here and dominates every pass.
   BLAKE3 is about 5–10× faster per core and parallel within one shard. This changes the
   signed registry format; digests already carry an algorithm prefix.
2. **Verified-file records for the client's own registry copy**, as workers now have. Refill
   passes then need no hashing, only reads. The client trusts its own disk the same way it
   trusts its own memory.
3. **Fewer copies in `assemble`.** Map the shards and build `QMatrix` views without copying
   them (the workers already do this with `W16::Shared`).
4. **Vectorized, multi-r rᵀW** (exact 31-bit limbs with f64 or i64 accumulation, several r per
   weight load). Matters once hashing is gone.
5. **Scale verifiers out.** Each client process has its own pool; several clients, such as
   API replicas, verify in parallel.
6. **Lazy embedding rows.** The client still copies the bf16 embedding table at startup:
   2.5 GB for a 152k × 8192 vocabulary.

**Not done, because it would change the verification model:** reusing one `r` across sessions.
Soundness per check would stay at 1/p, but one leaked set would then cover many sessions. Any
such change must be documented, reviewed and justified first.

## Security notes

- Pooled sets are as secret as the client's in-memory state: private files on the trusted
  client's disk, never sent anywhere, consumed once, bound to one kernel key. Anyone who can
  read the client's files can already read its keys and prompts.
- Cached metadata is public information: it derives from the public signed kernel.
- Verification still checks every outsourced product. Only *when* the client does its pass
  over the model has changed.
