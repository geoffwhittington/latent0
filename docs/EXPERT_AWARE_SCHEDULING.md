# Expert-Aware Scheduling & Residency for Sparse MoE in Latent0

> **Scope:** Architectural design & scheduling policy for **expert-aware shard placement and residency** (Phase 8), intentionally kept separate from the baseline sparse MoE execution implementation so that sparse execution speedups and scheduling speedups are measured independently.

---

## 1. Why Expert-Aware Scheduling Matters for Large MoE Models

Consider `Qwen/Qwen3-30B-A3B#unfused-q4` (`48` layers, `128` experts/layer, `top_k = 8`, `17.48 GB` total kernel bytes) and future `100B+` MoE models (e.g., `GLM-4.5-Air`, `DeepSeek-V3`, `Qwen3-235B-A22B`, `60–200 GB` in `q4_g32`):

1. **Skewed Expert Popularity (Zipf Distribution):**
   - Even with load-balancing losses during training, real inference traffic exhibits strong skew across experts by language, domain (code vs prose vs math), and layer depth: typically the top **20–30% of experts account for 60–75% of all token activations**.
2. **Consumer-Node RAM Constraints:**
   - For `Qwen3-30B-A3B#unfused-q4`, all 48 layers (`17.48 GB`) fit comfortably in RAM across 3 layer pieces on `32 GiB` workers (`~5.8 GB/worker`) — or even on a single `32 GiB` worker.
   - However, on **smaller consumer CPU nodes (4–8 GiB RAM budget)** or on **`100B–235B` MoE models (`60–150 GB` in `q4_g32`)**, a single worker holding a layer piece cannot keep all 128–256 experts resident simultaneously.
   - Without expert-aware placement, a small-RAM worker either thrashes its LRU cache across every token or cannot participate in large MoE pools at all.

---

## 2. Current Shard Layout vs Expert-Granular Shards

### Current Layout (Zero Re-Registration Sparse Execution)
- `layers.{l}.gu` (`196,608 × 2048`, `227.3 MB` in `q4_g32`): 14 row-strip shards (~16.8 MB each, ~19 experts/shard).
- `layers.{l}.down` (`2048 × 98,304`, `113.3 MB` in `q4_g32`): 7 row-strip shards (~16.8 MB each, all 128 experts' columns per shard).
- **Strength:** Zero re-registration, 100% compatible with both `DenseStrict` and `SparseRoutingDisclosed`, and when all shards of a piece fit in worker RAM (`17.48 GB` total for 30B), **0 disk/CDN reloads** occur while only `8/128` experts are read from DRAM per token.
- **Limitation on tight-RAM workers (`< 6 GB` per piece):** Each `down` shard spans all 128 experts' columns, so evicting cold experts independently of hot experts is impossible with row-split `down` shards.

### Expert-Aligned Sharding Extension (for Tight-RAM & 100B+ MoE)
For future expert-granular registration (`granularity: "expert"`):
- Pack each expert `(l, e)`'s three matrices `(gate_e, up_e, down_e)` into a single content-addressed **expert shard** (`~2.66 MB` in `q4_g32` for `Qwen3-30B-A3B`):
  - `layers.{l}.gu` regions: `[e*768, (e+1)*768] × [0, 2048]` and `[98304 + e*768, 98304 + (e+1)*768] × [0, 2048]`
  - `layers.{l}.down` region: `[0, 2048] × [e*768, (e+1)*768]`
- Keep `layers.{l}.qkv` + `layers.{l}.o` (+ `shared_experts` if any) in one always-hot **layer backbone shard** (`10.65 MB`).
- Because `VWorker` already executes on arbitrary `Region { tensor, rows, cols }` lists and `shards_for_sparse` already filters by region overlap, **the worker execution engine and per-expert Freivalds verifier require ZERO mathematical changes** to support expert-aligned shards!

---

## 3. Five-Pillar Expert-Aware Scheduling Design

### Pillar 1: Popularity-Driven Hot-Expert Residency (LRU-K / Frequency-Weighted Pinning)
- Workers already track per-shard access recency (`self.clock` in `VWorker::ensure`).
- Upgrade worker-local eviction for MoE shards from pure LRU to **TinyLFU / exponential-decay hit-rate scoring**:
  $$\text{score}(d) = \lambda \cdot \text{freq}(d) + (1 - \lambda) \cdot \text{recency}(d)$$
- Always pin layer backbone shards (`qkv`, `o`, `shared_experts`) above routed-expert shards.
- **Privacy invariant:** Hit counters are strictly aggregate across sessions on the worker and are **never** returned to other clients; in `DenseStrict` mode all experts have identical hit counts (100% uniform, zero leakage).

### Pillar 2: Expert-Subset Hosting for Small Consumer CPU Contributors
- Allow small-RAM contributors (e.g., 4–8 GiB laptops/desktops) to host a **disjoint expert subset** $E_m \subset \{0, \dots, E-1\}$ (e.g., 32 of 128 experts = `4.4 GB` across all 48 layers of `Qwen3-30B-A3B#unfused-q4`) within a single logical Shamir party `i`.
- Within party `i`, the client dispatches each selected expert $e \in S_l$ directly to the sub-worker holding $e$ in parallel within the same round:
  - `Op::Gu`: sub-workers return disjoint active expert rows; client concatenates them per party `i`.
  - `Op::Down`: sub-workers compute partial sums $y_i^{(m)} = \sum_{e \in S_l \cap E_m} W_{\text{down},e} m_{i,e} \bmod P$; client sums $y_i = \sum_m y_i^{(m)} \bmod P$!
- **Zero extra sequential RTTs:** All sub-workers for the `k = 8` active experts execute in parallel in the same `Gu` and `Down` rounds.

### Pillar 3: Hot-Expert Replication & Straggler Avoidance
- Coordinator tracks anonymized aggregate expert invocation counts (or model-level hot-expert profiles for opt-in sparse pools) and **replicates the top-25% hottest experts across multiple workers within the same operator/slot pool**.
- Combine with Latent0's existing **worker reputation & latency EMA** (`services/api/src/scheduler.rs`):
  - Select the fastest healthy worker holding expert `e` for each Shamir party `i`, avoiding slow/straggling nodes on the critical path.
  - Because `t + 1` of `n` Shamir parties suffice (`3 of 4`), slow workers for a given expert are naturally hedged out by the existing `hedge_deadline` mechanism.

### Pillar 4: Minimizing Cross-Worker Communication & Session Fan-Out
- Co-locate experts that co-occur frequently in the same token (`co-activation clustering` offline from public calibration text) onto the same sub-worker so a single token's `8` active experts hit **`2–3` sub-workers instead of `8`** per party — cutting Noise NK framing, TCP fan-out, and Ed25519 receipt signing overhead by `~3×`!
- Keep `qkv` + `o` + hot experts on the same worker per layer piece whenever RAM allows, avoiding extra worker hops between attention and MLP rounds.

### Pillar 5: Hard Security, Pool, and Shamir Party-Separation Invariants
Expert-aware scheduling MUST strictly obey every existing security boundary:

| Invariant | Enforcement Rule |
|---|---|
| **Shamir Party Separation** | Every logical party `i ∈ 0..n` MUST come from a distinct `operator` and distinct `worker_id` (enforced by `ExposureLedger::check_and_record`). Expert co-location and replication may ONLY occur **within** a party's operator boundary or across distinct replacement spares — NEVER placing two different Shamir share indices `(i, i')` on the same worker or operator! |
| **Pool Permissions & Eligibility** | Expert-subset placement respects `worker_pool`, `allowed_models`, minimum version policy, and quarantine status (`cheater_endpoint_keys`). Quarantined workers are immediately excluded from expert placement and hot-expert replication. |
| **Strict Privacy Default Unchanged** | `DenseStrict` sessions NEVER expose expert access frequencies or use routing-dependent worker selection; expert-aware sub-routing applies ONLY to explicit opt-in `SparseRoutingDisclosed` sessions. |
| **Exact Freivalds Soundness (`<= 1/P`)** | Per-expert Freivalds vectors $(r_e, v_e)$ verify every sub-worker's exact expert subset independently — if one sub-worker holding expert `e` cheats on `Gu` or `Down`, per-expert Freivalds pinpoints and quarantines that exact sub-worker without blaming honest sibling sub-workers! |

---

## 4. Recommended Rollout Order (Independent Measurement)

1. **Stage A (Measured Today):** True sparse MoE execution on existing whole-piece resident `q4_g32` shards (`Qwen3-30B-A3B#unfused-q4` on `9× c3-standard-8`) — isolates pure `8/128` sparse compute + wire savings with 100% RAM residency and 0 scheduling changes.
2. **Stage B (Next):** Expert-aligned shard cutting (`granularity: "expert"`, `~2.66 MB/expert`) + worker TinyLFU residency for low-RAM (`4–8 GiB`) consumer nodes running `30B–100B+` MoE models.
3. **Stage C (Scale-Out):** Co-activation expert clustering + hot-expert replication + reputation-weighted expert dispatch in `services/api/src/scheduler.rs`, benchmarked independently against Stage A/B on identical hardware.
