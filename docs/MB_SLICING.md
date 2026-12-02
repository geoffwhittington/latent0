# MB-scale slicing: sub-layer slices, zstd on the CDN, slice-level scheduling

> **Implemented 2026-11-21 (row slices; zstd transport not implemented).** What exists:
> * `crates/latent0-registry/src/slices.rs`: weight-balanced output-row slices per plan op.
>   Fused ops weigh A rows against B+C rows. The module derives the shards a cell needs from the
>   signed regions. Manifests stay v1: slices are computed from the signed plan, not declared.
> * Worker (`Job.slice`): downloads and holds only its slice's shards and returns only its rows.
>   Receipts name the slice (`op#rows j/r`) and its shards.
> * Client (`ss.rs`): `cells = pieces × slices` per party.
>   * Every cell of a party gets the same share (one share slot) with its own attempt, nonce and
>     receipt.
>   * Replies are merged per party, and Freivalds runs on the assembled reply.
>   * On failure, the per-slice check `v_S = Wᵀ(r masked to S)` pins the faulty cell, which is
>     replaced alone.
> * Product: `/v1/sessions {slices}` schedules cells as equal pieces (operators confined to one
>   party). `LATENT0_SLICES` in the SDK.
> * Evidence: `crates/latent0-engine/tests/sliced.rs` (real 135M, 1 MiB shards, 2 parties × 3
>   cells).
>   * Logits are bit-identical to unsliced.
>   * Each cell holds 227–289 of 502 shards.
>   * A tampering cell is pinned and replaced alone.
>   * Product stack (`results/product_bench/SmolLM2-135M-slices.json`): 2 slices × 3 parties on
>     6 contributors gave 6/6 outputs identical to unsliced and 0 rejected receipts. Each cell
>     held 291–319 MB of 462 MB. Decode was 0.248 vs 0.228 s/token, 8% slower because each round
>     has twice the messages on a model this small.
> * Not done: zstd transport (§2 measured at most a 1.36× gain); `slices[]` in the manifest
>   (not needed: derived); per-slice Freivalds vectors precomputed (computed on demand from the
>   verifier kernel when a check fails; the whole party is suspect if the kernel is not resident).
> * Cells hold more than 1/r of the piece because ≤1 MiB shards pack regions of several tensors.
>   Slicing-aware shard cutting (flush at slice boundaries) would close the gap.

Status: **spec, priority P1, implementation-ready.** Measurements in §2 are real (this box, single thread);
everything labelled *estimate* is computed, not measured.

Grounded in: `crates/latent0-registry/src/manifest.rs` (`ShardMeta`, `Region`, `register_stream` `max:BYTES`
packing, `assemble`, `shards_for_tensors`, `piece_tensors`), `crates/latent0-worker/src/worker.rs` (`Job.piece`,
`tensor_shards`, `tensors_apply`, `apply_op`), `crates/latent0-worker/src/cache.rs` (`fetch_once`, `.part`
resume, `PayloadHasher`), `services/api/src/scheduler.rs` (`plan_pieces`, `plan_grid`, `need`,
`kernel_layer_bytes`), `ckks/src/ss.rs` (round dispatch, compact replies, Freivalds).

## 1. What already exists (do not rebuild)

| Capability | Where | State |
|---|---|---|
| ≤ 16 MiB shards, row-block cut, packed across tensors | `register_stream`, granularity `max:16777216` (default, `latent0-ckks registry register --max-shard-bytes`) | **done**: Qwen2.5-0.5B = 114 shards (0.7–16.8 MB), Qwen2.5-7B = 906 shards |
| Shard = list of `Region {tensor, rows, cols}` + content-addressed payload | `ShardMeta` | done |
| Worker computes on regions without materialising tensors; per-shard LRU in a RAM budget | `worker.rs::tensors_apply`, `ensure` | done |
| Resumable, digest-checked download per shard; shared store with `flock` | `cache.rs` | done |
| **Assignment unit** | `Job.piece: [start, end)` — whole layers; worker downloads every shard of every tensor of those layers (`piece_tensors` → `shards_for_tensors`) | **the gap** |
| **Transport encoding** | raw payload bytes; digest over raw bytes | **the gap** |

So "MB slicing" is **not** a new shard format. It is (a) letting the scheduler assign *slices of a plan op*
smaller than a layer, (b) zstd transport encoding, (c) the client protocol to fan one op out over several cells of
one party.

## 2. Measurement: how compressible are real W16 shards?

Tool: `scripts/mb-slicing-zstd.py` (new; python3 + `zstd` CLI 1.5.7, `-T1 -b<level> -i1`, `nice -n 19`). Input:
real registered shard payloads from `.latent0-registry/cdn/shards`, **221 MB total**. "byte-split" = all low bytes
then all high bytes of every i16 (a trivial reversible transform; the 4-byte per-row scale prefix keeps 2-byte
alignment). Raw JSON: `results/mb_slicing_runs/qwen2.5-0.5b-fused-w16.json`, `.../qwen2.5-7b-unfused-w16.json`.

| Group (model, shards) | MB | order-0 i16 entropy (bits) → bound | zstd raw L1 / L3 / L9 / L19 | byte-split L1 / L3 / L9 / L19 |
|---|---:|---|---|---|
| 0.5B plain kernels (qkv/o, gu, down; shards 0,1,2,5,6) | 56.1 | 13.19 → 1.21× | 1.102 / 1.100 / 1.103 / 1.106 | 1.179 / 1.177 / 1.173 / 1.172 |
| 0.5B fused products (`fused_gu_o`, `fused_qkvnext_down`; 3,4,7,8) | 64.7 | 11.62 → 1.38× | 1.206 / 1.206 / 1.207 / 1.205 | 1.357 / 1.321 / 1.324 / 1.351 |
| 0.5B lm_head (100,101) | 33.6 | 13.94 → 1.15× | 1.043 / 1.041 / 1.043 / 1.042 | 1.096 / 1.096 / 1.096 / 1.096 |
| 7B unfused kernels (qkv, o, gu; 0,2,4,5) | 67.1 | 13.02 → 1.23× | 1.141 / 1.153 / 1.160 / 1.162 | 1.219 / 1.226 / 1.216 / 1.225 |

Throughput (MB/s, one thread, single iteration on a shared, `powersave` laptop — **±30% noise**; the fused-group
L3/L9 decompress dips are not reproducible enough to interpret):

| | L1 | L3 | L9 | L19 |
|---|---|---|---|---|
| compress, byte-split (range over groups) | 162–591 | 64–384 | 21–178 | 2.6–4.5 |
| decompress, byte-split | 1167–2119 | 429–1703 | 256–1424 | 947–2053 |

Conclusions:
1. **W16 is near-incompressible losslessly: 4–21% raw, 10–36% with byte-split.** Per-row power-of-two scaling
   uses the full 16-bit range, so the low byte is ~7.5–8.0 bits of entropy.
2. Byte-split zstd **reaches the order-0 entropy bound** (e.g. 7B: 1.22× vs bound 1.23×). Higher levels buy
   nothing: L19 is 50–100× slower to compress for ≤ 0.03× ratio. **Use byte-split + zstd L3.**
3. Decompression (≥ 400 MB/s) is never the bottleneck below gigabit links.
4. Fused product matrices compress best (1.32–1.36×) because their row scales leave headroom in the high byte.
5. Large download savings need **fewer bits per weight** (W8/W4: a different, lossy model), not entropy coding.

## 3. Slice model

**Slice** = an output-row block of one signed plan op: `(op, rows [a, b))`, containing *every region of every
tensor that contributes to those output rows*. For a single-tensor op that is a row block of the tensor; for the
fused layout `[A x₁ | B x₁ + C x₂]` the output rows of the B/C half need the **same rows of B and C** (and
A's rows form their own slices).

Why output rows (not columns): each cell returns a **disjoint** part of `y`, so the client concatenates; no
extra addition, and compact replies keep the same per-element bit width. Column slices would need the client to
add partial sums (allowed, linear, but doubles reply bytes for that op): not used.

Target size 16–32 MiB (the existing default is 16 MiB). An op smaller than the target is one slice; ops of
small models stay whole (SmolLM2-135M ops are ≤ 3.5 MB).

## 4. Manifest changes (schema `latent0.manifest.v2`; v1 still accepted)

All fields are inside the signed `ManifestBody`; new fields use `#[serde(default, skip_serializing_if = "…is_empty")]`
so **v1 manifests re-serialise to identical canonical bytes** and keep their digests.

```jsonc
// ManifestBody
"slices": [                                   // NEW: the scheduling unit
  { "id": "layer.3.round_a/rows[0..9341]",     // unique, stable
    "op": "layer.3.round_a",                    // PlanOp.name (must exist in execution_plan)
    "out_rows": [0, 9341],                      // rows of the op's output vector
    "shards": ["sha256:…", "sha256:…"],         // ShardMeta.shard_digest; their regions ∪ = exactly the
                                                //   contributing regions for out_rows (checked at verify)
    "bytes": 16776436 }                         // Σ payload_bytes (planning only)
],
"transport": [                                  // NEW: optional encodings of a shard on the CDN
  { "shard": "sha256:…",                        // ShardMeta.shard_digest
    "codec": "zstd-bp16",                       // byte-plane split (lo bytes, hi bytes) then zstd frame
    "level": 3,
    "encoded_bytes": 13700000,
    "encoded_digest": "blake3:…" }              // over the encoded bytes (resume + early reject)
]
// KernelInfo
"slice_target_bytes": 16777216                  // NEW (0 = no slices declared)
```

Invariants checked in `verify_manifest`:
- every `slices[].op` is in `execution_plan.ops`; the slices of one op tile `[0, out_rows_total)` without gaps
  or overlap;
- for each slice, the union of its shards' regions restricted to contributing tensors covers exactly its
  `out_rows` (for fused ops: the matching rows of both B and C);
- a shard appears in `transport` at most once; `codec` ∈ {`zstd-bp16`} else the entry is ignored (raw fetch).

**Verification of payload is unchanged:** `payload_digest` is over the *decoded* bytes, so the worker verifies
exactly what it computes with. `encoded_digest` only lets the fetch reject a corrupt/partial download before
decoding. CDN path: `shards/<hex>.zst` next to `shards/<hex>`.

## 5. Code touchpoints

| Component | File / function | Change |
|---|---|---|
| Registry: slices | `manifest.rs::register_stream` | `max:BYTES` packing must **flush at op-slice boundaries** and cut fused B/C row blocks in lockstep (today it packs `fused_gu_o[9341..9728]` with the next layer's `qkv` — fine for layer pieces, wrong for slices); emit `slices` |
| Registry: transport | new `crates/latent0-registry/src/transport.rs` | `encode_bp16_zstd(&[u8], level) -> Vec<u8>`, `decode(...)`; dependency `zstd` crate; write `<hex>.zst` in `write_shard` when `LATENT0_CDN_ZSTD` (default on) |
| Registry: verify | `verify_manifest` | invariants of §4; `Verified.slice_ix` |
| Registry: helpers | `shards_for_tensors` → add `shards_for_slices(v, &[slice_id])`, `slice_tensors_rows(v, slice) -> Vec<(tensor, rows)>` | |
| Worker job | `worker.rs::Job` | `piece: [usize;2]` stays; add `slices: Option<Vec<String>>`; when present, `piece_tensors`/`tensor_shards` are built from the slices only |
| Worker compute | `worker.rs::tensors_apply` / `apply_op` | when sliced, return **only the slice's output rows** (today: full-length vector with zeros); reply carries `out_rows`; receipt names `slice.id` |
| Worker fetch | `cache.rs::fetch_once` | prefer `<hex>.zst` if the manifest lists it; resume/`.part` over the encoded stream, check `encoded_digest`, decode into the content-addressed raw file, then the existing `payload_digest` check |
| Client protocol | `ckks/src/ss.rs` (round dispatch; owned by another agent — coordinate) | per party, send the op's share to every cell holding a slice of it; assemble `y_p` from slices by `out_rows`; compact `k` bound per op unchanged; hedge/lease per cell |
| Client verification | `ss.rs` Freivalds sets | keep `(rᵀW)` per op (check on the assembled y); **add per-slice `v_S = r_Sᵀ W_S`** (Σ_S v_S = rᵀW) for cheater attribution to a cell |
| Scheduler | `services/api/src/scheduler.rs` | cell = `(party, slice-bin)`; `plan_pieces` (layer DP) stays as the first level; a second level bin-packs slices (§6); `kernel_layer_bytes` → `kernel_slice_bytes` from `slices[].bytes` |
| Exposure ledger | `latent0-verify` | unchanged: every cell of party p holds slot p |
| Models catalogue | `models.json` `scheduler_estimates.supported_partition_boundaries` | `"layer"` → `"slice"` for models registered with slices |

## 6. Scheduler packing

1. Level 1 (existing): `plan_pieces(layer_bytes, s)` → contiguous layer ranges, so the round order stays
   "piece by piece" and a party's cell set is small.
2. Level 2 (new): inside a piece, if `need(piece_bytes) > mem` of the available workers, first-fit-decreasing
   bin-pack the piece's slices into bins of `mem_budget = worker_mem − 10% − 256 MiB` (inverse of `need`).
   Keep all slices of **one op** in as few bins as possible (each extra bin per op = one more full-share copy
   upload and one more straggler).
3. Warmth: `Cand.warm` becomes a set of slice ids; rank prefers workers holding most bytes of the bin.
4. I1 unchanged: an operator may hold any number of bins **of one party**, never of two (`plan_grid`).

Client upload cost of slicing (*estimate*): the seeded parties' shares are 32-byte seeds per cell, so only the
n−t full-share parties pay `(#bins holding the op − 1) × 61 bits × cols` extra per op. Download is unchanged.

## 7. Download-time model (*estimate*)

`t = bytes / ratio / link + slices × (request RTT / parallelism)`; ratio 1.2 (blended byte-split L3 from §2);
4 parallel requests, so the per-slice request overhead is ≤ 1–2% here and omitted.

| Per-worker download | MB raw | 25 Mbit/s | 100 Mbit/s | 300 Mbit/s | 1 Gbit/s |
|---|---:|---:|---:|---:|---:|
| one 16 MiB slice (first useful work) | 16.8 | 4.5 s | 1.1 s | 0.4 s | 0.1 s |
| Qwen2.5-0.5B kernel, whole (1 piece) | 1 667 | 7.4 min | 1.9 min | 37 s | 11 s |
| Qwen2.5-7B unfused, 1 of 4 bins | 3 537 | 16 min | 3.9 min | 79 s | 24 s |
| Qwen2.5-7B unfused, whole party | 14 147 | 63 min | 16 min | 5.2 min | 94 s |
| Qwen3-30B-A3B W16, 1 of 9 cells (`MOE_SHARDING.md`) | ≈ 6 700 | 30 min | 7.4 min | 2.5 min | 45 s |

For comparison, measured cold loads on this box: 0.5B 76 s, 1.5B 929 s (contention; fixed by `flock`)
(`results/model-scaling-analysis.md`). zstd saves ~17% of every row above; slicing changes *who* downloads what,
which is the larger lever (a 100 Mbit/s home worker can join a 7B job in ~4 min instead of 16).

## 8. Weight formats: W16 default, W4 optional

| Tier | Bytes/weight | Exactness | Freivalds | Model identity | Use |
|---|---:|---|---|---|---|
| **W16 per-row pow2 (default)** | 2 (+4 B/row) | exact limb kernel | unchanged | signed manifest of the W16 quantisation | all tiers |
| W8 per-row | 1 | easier (smaller \|W\|·cols bound) | unchanged | **different model** (new manifest, accuracy benchmark) | candidate |
| W4 group-wise (future) | 0.5 (+scales) | as W8 | unchanged (verification is over the integer matrix the manifest signs) | different model; needs quality benchmarks; packing changes `region_bytes` | 70B+ and edge workers; Qwen2.5-72B ≈ 143 GB/party at W16 → ≈ 36 GB at W4 (*estimate*) |

Lossless coding cannot close that gap (§2: ≤ 1.38×).

## 9. Test plan

| Test | Location | Asserts |
|---|---|---|
| `bp16_zstd_roundtrip` | `latent0-registry` unit | decode(encode(x)) == x for random and real-shaped i16 payloads, odd row counts, i32 payloads (codec refuses or uses bp32) |
| `v1_manifest_digest_unchanged` | `latent0-registry` unit | an existing v1 manifest (fixture) round-trips to the same canonical bytes and `model_digest` |
| `slices_tile_every_op` | `latent0-registry` unit | for 135M fused/unfused and a synthetic 0.5B-shaped arch at 16 MiB and 4 MiB targets: slices tile each op, fused B/C rows aligned, union of slice shards == all shards |
| `verify_rejects_bad_slices` | `latent0-registry` unit | gap, overlap, unknown op, slice shard missing a contributing region → `verify_manifest` error |
| `fetch_prefers_zst_and_resumes` | `latent0-worker` cache test (HTTP range server already in `http_range_resume_and_bearer_auth_work`) | interrupted `.zst` download resumes; corrupt encoded byte → rejected by `encoded_digest` before decode; decoded bytes pass `payload_digest`; raw fallback when no transport entry |
| `sliced_worker_returns_only_its_rows` | `latent0-worker` unit | job with 2 slices of one op: outputs equal the corresponding rows of the unsliced worker's output, bit-exact |
| `sliced_party_matches_unsliced` | `ckks/tests/` (new, serialised with the SS mutex) | SmolLM2-135M registered at a 1 MiB target so ops split; party = 2–3 cells; tokens and logits bit-identical to unsliced; Freivalds passes |
| `cheating_slice_is_attributed` | same | one cell tampers its rows → rejected; per-slice check names that cell; replacement LOAD of that slice only |
| `slice_scheduler_packs_and_respects_i1` | `services/api` scheduler unit | bins fit `need`; an operator never in two parties; slices of one op in ≤ ⌈op_bytes/mem⌉ bins |
| Measurement (evidence) | `results/mb_slicing.md` | real stack, Qwen2.5-0.5B with 4 MiB slices over 2 cells per party: cold join time, decode s/token vs unsliced, bytes up/down |

Gate (proposed for the P1 item): a 3-party job where at least one party's op is served by ≥ 2 sliced cells
produces bit-identical verified output to the unsliced run on the real stack, a tampering cell is caught and
replaced, and `.zst` transport is used with the measured byte saving reported.

## Threat-model note: slicing and collusion (review 2026-11-21, finding 3)

Every cell of party i holds party i's full share; it computes only some output rows. No single
cell learns more than an unsliced worker. But with R cells per party from R different accounts,
**up to n·R accounts each hold one share**. A colluding group then needs one cell in each of
t+1 parties out of n·R workers instead of n. The collusion bound weakens as R grows.

Current mitigations:
- R ≤ 8 (API).
- The scheduler never places one operator in two parties.

Recommended before using slicing in the open pool:
- prefer one operator (account) for all cells of a party (that still splits memory across
  their devices);
- otherwise count R in the pool-admission risk model (`docs/CREDITS_AND_SDK.md`).

Self-hosted operator networks (one operator per party) are unaffected.
