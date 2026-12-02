# Security invariants under the scaling work (S-track)

This file lists the guarantees the S-track changes must preserve. For each change it gives
the argument for why the guarantee still holds and the test or evidence that backs it. It is
not a proof. Latent0's confidentiality rests on a threshold assumption: fewer than t+1
shares of any job reach one trust domain. Its integrity rests on Freivalds checks of every
outsourced linear map, plus signed plans and receipts. **Neither is "cryptographically
secure inference" in general.** Non-linear steps run on the trusted client, and the
threat model is in `docs/EXPERIMENT4.md`.

## Invariants

| # | invariant | where enforced |
|---|---|---|
| I1 | A worker (or one operator's workers) never holds more than one share slot of a job. | exposure ledger (`latent0-verify`), API quorum selection (S2) |
| I2 | Workers and the coordinator see only Shamir shares (t=2 of n=3 by default), never plaintext activations, prompts, tokens or outputs. | client (`ss.rs`), Noise NK end-to-end links through the relay |
| I3 | Every outsourced linear map is Freivalds-checked with fresh secret vectors; every round has a signed receipt and checkpoint. | `ss.rs` `VCtx` |
| I4 | Workers execute only operations listed in the coordinator-signed plan of a signed model manifest. | worker (`latent0-worker`), registry |
| I5 | Client↔worker traffic is end-to-end encrypted (Noise) and the worker identity is pinned. The relay origin must equal the configured coordinator origin. | `latent0-proto`, client endpoint check |
| I6 | Telemetry and capability reports carry no user data. | `latent0-sysinfo` (hardware facts only), CLI capability strings |

## Changes in this work and why they keep the invariants

### S1. Client-side speculative decoding (`ckks/src/spec.rs`)
- **What changes for workers:** a decode pass carries `k+1` positions instead of 1, which
  is the same kind of batch a prefill sends. The width is **fixed** per daemon
  configuration, so the batch size reveals nothing about acceptance (I2).
- **Metadata:** workers can count passes. Without speculation the count equals the number
  of generated tokens; with speculation it is ≤ that number and depends on how predictable
  the text is to the draft. Request length is already disclosed today. The pass count adds
  a coarse predictability signal. **Recorded as disclosed metadata, not hidden.**
- **Integrity (I3):** a draft token is kept only when it equals the argmax of the target
  logits that were computed, and Freivalds-verified, in that pass. A wrong or malicious
  draft can waste compute but cannot change the output. Tests:
  `ckks/tests/speculative.rs::{speculative_output_equals_verified_greedy_and_cuts_passes,
  a_different_draft_never_changes_the_output}`.
- **The draft runs only on the trusted client**, on data the client already holds.

### S1. RTT-adaptive prefill protocol (`ckks/src/daemon.rs`)
- Picks between two plan-listed protocols (fused or plain ops) from the prompt length and
  the measured round cost. Both are signed, verified protocols (I3, I4). Workers already
  see the prompt length (row count), so the choice reveals nothing new.

### S1. Client-side LM head (`Session::local_lm_head`)
- The client computes `norm(h)·Eᵀ` from the public tied embedding table it already holds.
  Workers see one round fewer, so they learn strictly less. Nothing extra is outsourced,
  so no verification is lost. Test: `local_lm_head_saves_a_round_per_pass_with_identical_output`.

### S1. Qwen2 attention biases
- Biases are public and are added by the client after reconstruction. The outsourced map
  stays the same signed linear map (I3, I4).

### S2. Concurrent sessions per worker (coordinator relay slots, worker relay loops)
- Each session is a separate job with a fresh Noise handshake, fresh shares, fresh
  Freivalds vectors and its own exposure-ledger admission. A worker serving two jobs holds
  one slot of each, never two slots of one job (I1). Each session runs on its own isolated
  party host process.
- The coordinator pairs each client with one idle relay. Pairs never cross: test
  `one_worker_serves_concurrent_sessions_through_several_relays`.

### S2. Operator-distinct quorums (API scheduler)
- Workers may declare an operator label, `operator:<label>`. The scheduler never places
  two workers with one label in a quorum or its replacement set (test
  `quorums_never_contain_two_workers_of_one_operator`). Unlabelled workers are each their
  own domain.
- **Unresolved assumption (Sybil):** labels are self-declared. An operator running several
  accounts or labels can still collect t+1 shares. Today's API mitigates this
  structurally: it schedules a user's requests only on **that user's own** workers, so the
  data owner is the only operator involved. A cross-account network needs operator
  identity bound to an account with Sybil cost (KYC, stake or reputation). That decision is
  open and must be made before cross-account scheduling ships.

### S3. GPU share kernel (`crates/latent0-gpu`)
- **What runs on the device:** `W·s mod p` for the worker's own share, which is exactly the
  data the worker CPU already holds (public weights, one share). The device belongs to the
  worker's trust domain, so no new party sees anything (I1, I2 unchanged).
- **Integrity (I3):** results are bit-identical to the CPU kernel by construction. Every f32
  partial sum is an integer below 2^24, and the tests compare every output on three
  adapters. More importantly, correctness is not trusted: the client Freivalds-checks every
  party output against its own registry copy, so a wrong GPU result is a rejected round.
- **Plan integrity (I4):** the device only executes the matrices of signed plan operations
  that the worker already resolved. The device copy of a matrix is dropped with the matrix,
  so an evicted shard cannot leave stale weights in use.
- **Residual:** GPU memory is not zeroised between jobs. It holds one share of earlier jobs,
  like the worker's own RAM does. Same trust domain, so no change in exposure.

### S4. Shared weight pages on one host (`LATENT0_SHARED_CACHE_DIR`)
- Co-located party processes map one content-addressed shard store read-only. Shards are
  digest-checked over the mapped bytes on every load, installed by rename only, and set to
  mode 0444.
- **Integrity:** a process with write access to the store could modify a mapped file in place
  after the digest check. A `MAP_PRIVATE` mapping then sees the change. That process would
  have to be in the same Unix account, which is the same trust domain. The client's Freivalds
  checks still reject any wrong product.
- **Availability:** one process's LRU eviction can delete a shard another process is about to
  open, which costs a re-download. Live mappings are unaffected (test
  `mapped_reads_verify_the_digest_and_share_the_same_file`). Benchmarks set the cache limit
  above the model size.
- Single-host mode is a benchmarking aid. The deployment the threshold assumption needs is
  one party per operator, per host.

## Independent review (2026-11-19) and resolutions

A fresh reviewer agent got the diff `af8817f..HEAD`, the gate and the invariants, but not
the author's conclusions. Findings and status:

| # | finding | severity | resolution |
|---|---|---|---|
| 1 | A stop token proposed by the draft and accepted by the target left its KV position, so the daemon's prefix cache panicked (`seq[..kv_len]`). | high | Fixed: the stop token is no longer counted as accepted, and both KVs are truncated to the kept tokens. Regression test `accepted_stop_token_from_the_draft_ends_cleanly` asserts `kv_len ≤ seq.len()`. |
| 2 | Operator-distinct selection could stall the global queue: the oldest task is unsatisfiable and is re-picked forever. Shares were sized from the raw worker count. | high | Fixed: eligibility and allocation count **distinct operators** in SQL (the same key as the Rust selector), so an unsatisfiable task is skipped and does not block others. |
| 3 | Client-side LM head on an untied model loaded client-only would multiply by the embedding table. | high | Fixed: `PublicModel.lm_head_is_embed` is decided from the files; the local head is only allowed when the head is the embedding table. |
| 4 | Operator labels never reached the exposure ledger (workers reported their worker id). The E2EE claim path ignored operators. | medium | Fixed: the CLI passes the label as the worker's operator, an explicit label overrides the persisted one (test), and the E2EE path picks operator-distinct workers. |
| 5 | The S1 speed-up was measured with a formula that favours speculation; the client timer shows 1.98× at 50 ms; single runs. | medium | Accepted: the docs now give client-timer numbers. The S1 gate is **not met** on this evidence. Repeated runs (median) are required. |
| 6 | "Identical output" is not guaranteed by design (batch scaling, f32 local head); the evidence was a 160-char preview. | medium | Documented. The benchmark now records the full-output SHA-256. |
| 7 | Timing side channel: the extra draft forward on full acceptance, and per-token streaming work between passes, reveal acceptance. | low-medium | Partly fixed: the draft now always feeds all k proposals, so draft work per pass is constant. **Residual:** per-accepted-token tokenizer/streaming work (sub-millisecond) and the pass count itself remain observable to workers. |
| 8 | Slot capacity could be oversubscribed under concurrent claimers (snapshot count). | low | Fixed: capacity is re-read per candidate after the row lock, in a fresh statement. |
| 9 | Thread/RAM split exceeded the caps (sessions > threads gave ≥1 thread each). Party hosts duplicate shard RAM. | low | Fixed: the config refuses `max-sessions > max-threads`. RAM duplication is addressed by shared read-only weight pages (`W16::Shared`, S4). Concurrent party hosts sharing one cache directory are **not yet verified** safe. |

Flagged to the user as security-relevant: 2, 4 and 7.

## Second independent review (of the fixes) and resolutions

A fresh agent reviewed `cddeb7e`/`3b3d1a7`. It found **no privacy break**: no path puts two
shares of one job with one operator. Its findings and the fixes in `ee08c50`:

| # | finding | severity | resolution |
|---|---|---|---|
| 1 | `W16::shared` could be made unsound from safe code: length overflow, and a byte source that changes between calls. | medium | Now an `unsafe fn` with a stable-bytes contract. Length arithmetic is checked, and the pointer is captured once. Overflow test added. |
| 2 | Queue stall remained when one operator filled the first 64 candidate rows. | medium | `DISTINCT ON (operator)` before the LIMIT. The dispatcher also skips a task it cannot claim during this pass. |
| 3 | E2EE claim path had no post-lock capacity check, and `LIMIT 8` before deduplication. | low-medium | Each pick is locked and its capacity re-read; operators deduplicated over up to 256 candidates. |
| 4 | A chosen label could equal another worker's default ledger domain (griefing via blocks). | low-medium | Ledger operators are namespaced `op:<label>` / `id:<worker>` (test). |
| 5 | Session/thread/label limits were only checked in `configure`. | low | Checked on every config load. |
| 6 | SQL and Rust operator rules differed in edge cases. | low | One rule (first valid label, byte length). The same cases are checked in Rust tests and on PostgreSQL. |
| 7 | The stop test might not exercise the in-pass stop path. | low | `stop_in_pass` stat; the test asserts the path ran. |
| 8 | `dist.rs` still fell back to the embedding table for untied heads. | low | It now errors instead. |

A regression from fix 4 of the first review was caught on the real stack and fixed:
- Once operator labels reached the ledger, the API could no longer map signed readiness
  records to its workers. Every task failed with "references an unassigned worker".
- Workers now advertise `verified-id:<Ed25519 id>`, and the API maps on that. The mapping is
  bookkeeping only and is restricted to the task's assigned workers.

## Open items (must be resolved before any `verified` claim on S1/S2)
- S1 gate: repeated 50 ms runs (median, client timers) showing ≥2×, or the gate stays unmet.
- Pass-count metadata under speculation: decide whether to pad passes. Padding costs
  throughput.
- ~~Safety of concurrent party hosts sharing one worker cache directory.~~ Argued above (S4):
  integrity holds through digest checks and Freivalds; eviction races cost availability only.

## Third independent review (S3/S4 night work, `46d3883..a9b014c`) and resolutions

A fresh reviewer received the diff, AGENTS.md and the invariant list (not the author's
arguments). It found **no high-severity issue**. Its conclusions on the main areas:
- **GPU kernel:** exact for every input class it could construct (`i16::MIN`, shares up to
  p−1, odd columns, row chunks, 64-bit segment sums, negative group sums).
- **Streamed Freivalds sets:** identical to the resident path, read from the client's own
  registry origin with fresh randomness.
- **Shard loading:** no path found where unverified shard bytes are used.
- **Invariant I1:** no change puts more than one share slot of a job into one trust domain.

| # | finding | severity | resolution |
|---|---|---|---|
| 1 | Streaming the verifier kernel panicked on I/O failure (`expect`). Background refills were uncapped: every session could start a whole-model re-read. | medium | `freivalds_set` returns `Result` and the session reports the error. One refill per kernel at a time (`FV_REFILLING`). |
| 2 | "GPU output is always Freivalds-checked" held only in verified mode, but the GPU was installed for every party host. | medium | The GPU is installed only for verified workers (`LATENT0_WORKER_DIR`). Elsewhere it is ignored with a message. |
| 3 | Shared store: a same-user process can modify a 0444 shard in place after a peer verified and mapped it (`MAP_PRIVATE` shows the change). The honest peer then fails Freivalds and is blamed; truncation causes SIGBUS. | medium | No wrong output can be accepted. Documented as **single-operator only** in the CLI help and here. Never share a store between operators. |
| 4 | GPU buffer limits were incomplete: shares/out unchecked, a `max` that should be `min`, power-of-two rounding over the binding limit, division by zero on empty matrices, staging buffer left mapped on error, mutex poisoning. | low | `Gpu::fits` checks every buffer against binding and buffer limits, and the job falls back to the CPU otherwise. Bindings use exact sizes. Errors unmap the staging buffer, mutexes tolerate poisoning, and any device error falls back to the CPU kernel. |
| 5 | The signed `loaded` receipt now attests that shards not preloaded within the RAM budget are present with the right length, not that their digests match. | low | Documented: digests are checked when each shard is loaded, before it is used. |
| 6 | Shared-store races: one process removing a bad copy by path can delete a good copy a peer just installed; eviction between fetch and read fails a load. | low | Availability only. Documented. |
| 7 | GPU memory is not counted in the worker RAM budget (system RAM on an integrated GPU), and pooled share buffers keep the last job's share limbs. | low | Documented. The data stays in the worker's trust domain. |
| 8 | Environment passed to env-cleared party hosts. | low | Only `LATENT0_GPU*`, `LATENT0_SHARED_CACHE_DIR` and `LATENT0_MMAP_WEIGHTS` are passed, none of them secret. The Vulkan loader can load implicit layers from the user's home directory; that is host code, not a new party. |

**Correction (2026-11-20).** The review accepted
`streamed_verifier_kernel_still_catches_cheaters` as coverage of the streamed path, but the test
ran without `LATENT0_CLIENT_KERNEL_CACHE=1` and so exercised the per-session path instead. It
now enables the long-lived kernel cache and asserts that streamed sets were computed
(`ss::streamed_freivalds_sets`). It passes: honest output is identical, and tampered and
wrong-weight outputs are caught. The 7B real-stack runs had already used the streamed path
with 0 rejected receipts.

## S4/S5 follow-up (2026-11-20): persistent verifier state, worker verified-file records, fresh spares

- **Persistent Freivalds sets** (`ckks/src/fvpool.rs`, `docs/LARGE_MODEL_STARTUP.md`).
  - Secret sets for large kernels are stored on the trusted client's disk (files 0600,
    directory 0700) and bound to the kernel key (model digest plus plan digest).
  - Each set is consumed once: claimed by an atomic rename and deleted before use.
  - Test `fvpool::tests::sets_are_consumed_exactly_once_and_bound_to_their_kernel` covers
    never handing out a set twice, refusing another kernel's set and the directory
    permissions. `streamed_verifier_kernel_still_catches_cheaters` runs with sets taken
    from the pool.
  - Exposure is the client's own disk, the same trust as its memory. Sets still differ
    per session.
- **Cached verifier metadata.** Scales and row norms come from the public signed kernel and
  are keyed by its digests. A stale or foreign file is ignored.
- **Streamed registry shards are hashed once,** in `assemble` against the signed manifest,
  in parallel. The length-only reader is used only on paths that end in `assemble`.
- **Worker verified-file records.** An unchanged file (same inode, length and ctime, which an
  unprivileged process cannot set) is mapped without re-hashing. Any modification is
  re-hashed and rejected (test `unchanged_files_are_not_rehashed_and_any_change_is`). Same
  trust domain as the worker's cache; client Freivalds checks are unaffected.
- **Fresh spares (S5).** A replacement worker requested at failure time, or substituted for a
  worker unreachable at session start, is pinned by its identity key and admitted through the
  client's exposure ledger exactly like a claim-time spare. The API offers only the task
  owner's workers, of an operator holding no share of the job. Tests:
  `failed_remote_worker_is_replaced_by_a_spare_requested_at_failure_time` and
  `worker_unreachable_at_session_start_is_substituted_by_a_requested_spare`.

## Digest agility (BLAKE3 for shard payloads) and verifier-pool hardening (2026-11-20)

- **What changed.** Shard *payload* digests name their algorithm. New registrations use
  `blake3:` (`LATENT0_PAYLOAD_DIGEST=sha256` keeps the previous behaviour); existing `sha256:`
  registrations keep working. Content addresses (`shard_digest`), manifest digests, the
  Ed25519 signature and receipts are unchanged.
- **Why.** Measured here: SHA-256 ~190 MB/s per core; BLAKE3 ~3 GB/s per core and ~11 GB/s
  over 4 cores. Every full pass over a large model (worker load, client metadata, Freivalds
  refills) was dominated by SHA-256.
- **Security.** BLAKE3 is a 256-bit cryptographic hash with collision and second-preimage
  resistance comparable to SHA-256 for this use. The algorithm is taken from the *signed*
  manifest, never from the payload or the transport.
  - A digest verifies only under the algorithm it names: no cross-acceptance, and an unknown
    algorithm never verifies (test `payload_digests_verify_under_the_algorithm_they_name`).
  - Changing an algorithm label would invalidate the manifest signature.
- **Verifier set pool.**
  - `LATENT0_FV_POOL_DISK=0` keeps secret sets in memory only (test
    `memory_only_pool_never_writes_sets_to_disk`).
  - Consumed set files are overwritten with zeros before they are unlinked. This is best
    effort: SSDs and copy-on-write filesystems may retain blocks, so use full-disk encryption
    for data at rest.
  - The pool directory carries a `CACHEDIR.TAG`, so backup tools that honour it skip it.

## Fourth independent review (S5–S7: piece scheduler, fresh spares, reputation, telemetry, BLAKE3) and resolutions

A fresh reviewer received the diff `22b8d51..HEAD`, AGENTS.md and the invariant table.

**Found correct:**
- **Operator isolation:** no path puts two share slots of one job in one trust domain. The
  planner binds each operator to one party; claim-time and fresh spares exclude job operators;
  the client exposure ledger is applied to every worker, including start-time substitutes and
  replacements.
- **Selection SQL:** row locks and capacity re-reads are correct; no SQL injection.
- **Identity:** spares cannot bypass identity pinning.
- **BLAKE3:** the algorithm comes only from the signed manifest; there is no cross-acceptance.
- **fvpool and cache marks:** consume-once and kernel binding are correct.

| # | finding | severity | resolution |
|---|---|---|---|
| 1 | Job outcomes were mapped to account workers through the self-declared `verified-id` capability, so a cheater could omit or spoof it, evade quarantine, or claim another worker's record. | high | Outcomes are now attributed by the **pinned Noise identity key** the scheduler assigned and the handshake authenticated (`workers.public_key`). The client records it in `per_worker`, `cheater_endpoint_keys` and `departures` (test `outcomes_are_attributed_by_pinned_key_not_by_self_declared_labels`). |
| 2 | Outcomes were recorded only for successful jobs, so a cheater whose cheating failed the job was never quarantined. | high | A verified session that ends in an error publishes its per-worker facts (failed checks, departures). The daemon sends them with the error, and the API records them before failing the task. |
| 3 | Fresh spares ignored quarantine. | medium | The quarantine filter is applied to fresh spares too. |
| 4 | Re-registering a worker id escaped quarantine. | medium | Quarantine applies to the worker id **or** the same Noise identity key. A new key is a new identity: reputation is not Sybil resistance (documented). |
| 5 | A huge advertised `mem:` value overflowed the aggregate sums, failing the summary and freezing availability for everyone. | medium | Capability values are clamped to 2^40 with numeric arithmetic; the availability update runs independently of the summary. |
| 6 | Fine-grained public counts (1-minute buckets, small numbers) could reveal one user's request timing and answer length. | medium | User-activity counts below k = 5 (sessions below 3) are suppressed to null, tokens are suppressed with them, and buckets are coarser (1h → 10 min, 24h → 30 min). The page says when counts are hidden. |
| 7 | `/history` caused database work per visitor; `/stream` was unbounded. | low | History is served from a 30 s in-memory cache per range; at most 256 concurrent SSE streams. |
| 8 | Failure classification matched substrings of reason text that may contain worker-chosen labels. | low | The client derives a structured departure `kind` from its own fixed reason prefixes (test); the API uses the kind. |
| 9 | Unknown tiers defaulted to probation; probation (1.3) ranked ahead of reserve (1.5). | low | Unknown or quarantined tiers are skipped (fail closed); probation's factor is 1.6. |
| 10 | Override audit events were pruned and cascaded with the worker. | low | Append-only `tier_override_audit` (migration 0013): no cascade, no retention. |

Remaining known limit: the readiness or warmth mapping (cache bookkeeping) still uses the
self-declared `verified-id`. A lying worker can only misattribute cache warmth, which affects
ranking, never admission.

