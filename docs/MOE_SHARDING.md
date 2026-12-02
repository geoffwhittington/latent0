# Expert-aware sharding for MoE models

> **Option B implemented 2026-11-21** for GraniteMoE (`ibm-granite/granite-3.1-1b-a400m-instruct`,
> 32 experts, top-8).
> * `latent0::model::canonical_tensor` gives the dense view: all experts' gate/up stacked, all
>   down projections side by side, multipliers folded into public weights.
> * The client evaluates the router and the top-k softmax on its own residual and scales each
>   expert's activations. Unselected experts' down-projection inputs are shares of zero.
> * Evidence (`crates/latent0-engine/tests/moe.rs`): 3 isolated parties, Shamir 2-of-3,
>   Freivalds on all 679 rounds; private greedy tokens identical to plaintext; max |logit error|
>   0.0073; 0 check failures.
> * The expert-group 2D scheduling of §5 is not built: MB row slicing (`docs/MB_SLICING.md`)
>   already splits the large expert matrices across cells of a party, which serves the same
>   memory goal.
>
> Original status: **design** (no MoE code existed; `models.json` lists `qwen3-30b-a3b`, `qwen3-235b-a22b`, `glm-4.5(-air)`
as `alpha` with `"components": []`). Grounded in `services/api/src/scheduler.rs` (`plan_pieces`, `plan_grid`,
`fill_open`, `spares`, `need`), `ckks/src/shard.rs`, `crates/latent0-registry/src/manifest.rs` (shards =
rectangular `regions` of kernel tensors, default `max:16777216`), `ckks/src/ss.rs` (rounds, compact replies),
`docs/PLAN_DAG.md` (§2 coverage: MoE is **partial**).

Not an encryption system. "Leak" below means information the worker or the coordinator relay learns beyond
one Shamir share, under the usual threshold assumption.

## 1. Reference model: Qwen3-30B-A3B (numbers from its public `config.json`)

Source: `huggingface.co/Qwen/Qwen3-30B-A3B/config.json` (fetched 2026-11-20): `hidden_size` 2048,
`num_hidden_layers` 48, `num_attention_heads` 32, `num_key_value_heads` 4, `head_dim` 128, `num_experts` 128,
`num_experts_per_tok` 8, `moe_intermediate_size` 768, `vocab_size` 151936, untied embeddings, no shared expert.
Derived (computed, W16 = 2 bytes/weight; per-row scales ≈ +0.1%, ignored):

| Quantity | Params | W16 bytes |
|---|---:|---:|
| attention per layer (q 4096×2048, k,v 512×2048, o 2048×4096) | 18.87 M | 37.7 MB |
| router per layer (128×2048) | 0.26 M | 0.5 MB |
| one expert (gate+up 1536×2048, down 2048×768) | 4.72 M | **9.44 MB** (fits one 16 MiB shard) |
| all 128 experts per layer | 604 M | 1.21 GB |
| one layer | 623 M | 1.25 GB |
| model (48 layers + embed + untied head) | 30.5 B | **60.4 GB kernel per party** (embedding stays on the client) |
| active per token (attn + router + 8 experts, ×48, + head) | 3.04 B | — |

GLM-4.5 class (160 routed experts, 8 active, plus a shared expert, `models.json`): same design; the shared
expert goes into the shared shard. Not quantified here (config numbers not checked).

## 2. Shard layout

Built on the existing registry: a shard is already a list of `regions` (tensor, row range, col range), and
the worker computes on regions without materialising tensors (`worker.rs::tensors_apply`).

| Shard kind | Content | Size (Qwen3-30B-A3B) | Tensor names (new) |
|---|---|---|---|
| shared[l] | `layers.{l}.qkv`, `layers.{l}.o`, (shared expert), **not** the router (§3) | 37.7 MB → 3 × ≤16 MiB shards | unchanged |
| expert[l][e] | `layers.{l}.experts.{e}.gu` (1536×2048), `layers.{l}.experts.{e}.down` (2048×768) | 9.44 MB → 1 shard | new |
| expert group [l][g] | experts `g·E/G .. (g+1)·E/G` | 9.44 MB × E/G | packing of expert shards |

Registry change: `register_stream` emits per-expert tensors; `max:BYTES` packing must **not** pack two experts'
regions into one shard (an expert shard is the unit a holder downloads), i.e. flush the open shard at each
expert boundary.

## 3. Rounds per pass

The router is 0.26 M weights. The client holds the reconstructed residual `h` in plaintext after the o round, so
**the router runs on the client** (like `local_lm_head`): no round, no worker exposure, no Freivalds needed.

| Protocol | Rounds per layer | Per pass (48 layers + head) | Notes |
|---|---:|---:|---|
| unfused MoE: qkv → o → [C: router, top-k] → expert gu → expert down | 4 | 194 | same count as dense unfused |
| dense-style fused (2/layer) | — | — | **not practical**: fused products `gu·o` / `next_qkv·down` per expert add ≈ 0.5–1 GB/layer of product matrices; and gu can only be fused into round A if every expert is computed |

Estimate (not measured): at 50 ms RTT, 194 × (50 + ~5) ms ≈ **10.7 s/token** before speculation, compared with the
measured 8.63 s/token for Qwen2.5-7B unfused (114 rounds, `results/distributed-performance-optimization.md`).

## 4. The router privacy problem

The expert ids per token per layer are a function of the token and context. A worker (and the coordinator relay,
which sees *which* worker gets traffic even through Noise links) that learns them gets a 48 × C(128, 8) signature
per token. Treat that as **plaintext-equivalent leakage** for design purposes (published MoE routing analyses show
routing is highly token-dependent; we have not run an inversion attack ourselves — R-item to add to the attack suite).

Where the leak enters:
1. the request names the experts (`gu` for experts {e₁..e₈});
2. with expert-group sharding, *which holders* are contacted (visible to the relay as well);
3. the per-round reply size, if it depends on the number of experts.

### 4.1 Options, costed for Qwen3-30B-A3B

Per token, Shamir t=2 of 3 (product config). Bytes use today's wire: upload 61 bits × (n−t = 1) full-share
party (the other parties get seeds), download ≈ 52 bits × (t+1 = 3) compact replies (`results/bandwidth.md`). One
holder per party holds all experts of a layer for this table; per-group holders add upload copies only for the
full-share party. All **estimates (computed from config)**, nothing measured.

| Option | Experts computed per token per layer | Worker GMAC per token per party | Client ↑ / ↓ per token | Leak |
|---|---:|---:|---:|---|
| A. selected only (naïve) | 8 | 3.04 | 5.3 MB / 20.3 MB | **full routing** to holders; contact pattern to relay |
| B. all experts (memory sharding only) | 128 | 30.2 (**9.9×**) | 39.0 MB / 192.8 MB (**9.5×** down) | none from routing: every holder gets every expert's input; down inputs of unselected experts are **shares of zero** (indistinguishable), and the down outputs of all experts in a holder sum into one 2048-vector |
| C1. fixed fan-out F=16 (8 real + 8 random dummies) | 16 | 4.85 (1.6×) | 7.5 MB / 31.8 MB | holder learns a 16-set ⊇ the true 8-set per layer; dummies uniform → each named expert is real w.p. 1/2; frequency analysis over a session still informative |
| C2. fixed fan-out F=32 | 32 | 8.48 (2.8×) | 12.0 MB / 54.8 MB | 32-set ⊇ true set; real w.p. 1/4 |
| C3. group-level fixed fan-out (G holders, all contacted every token, each computes all its experts) | 128 | = B | = B | = B (hides from relay too); this is B with G-way memory sharding |
| D. cross-request batching (B tokens from different users per round, rows re-permuted by the client every round) | 8 per row | ≈ 3.04 (batched kernel: 4-row pass = 2.18× a 1-row pass, measured `kernel_bench`, so per-row cost ↓ ~45%) | as A | holder sees B **unlinkable** expert-sets per layer; attribution to a user 1/B; linkage across layers broken by re-permutation; needs one trusted client serving B users (cloud-API `serve-client`), not available to a single desktop user |
| D′. batching + hide per-row assignment (compute every expert in the batch union on every row) | E·(1−(1−k/E)^B)/… | union(B) per token: B=4 → 29, B=16 → 82, B=64 → 126 experts | ↑ grows with union | worse than C for B ≥ 4: **not recommended** |
| E. oblivious routing via R4 MPC | ≥ 128 (oblivious access to public weights must touch every expert unless a distributed ORAM is used) | ≥ B plus MPC overhead | client ↓ ≈ input+output only | none from routing, under honest majority among co-located workers |

Reading of the table:
- **B is the only option with zero routing leakage that works today** (all pieces are covered linear maps plus
  zero-shares). It costs ~10× worker compute and ~9.5× client download: ~230 MB per token, which is impractical
  over home links (≈ 18 s per token at 100 Mbit/s down) but plausible for a cloud/LAN client.
- **C is a leakage dial**, not a privacy guarantee; it must be presented as "routing partially hidden".
- **D** is the cheapest real mitigation and also a throughput win, but only applies where one trusted client
  already sees many users' plaintext (the cloud API tier). It does not help end-user-held clients.
- **E**: a distributed ORAM over expert weights (3-party, honest majority) could make oblivious routing
  sub-linear in E — a research question (cost dominated by moving 9.4 MB expert blocks between workers).

Recommendation: ship MoE in **mode B for the private tier** (with expert-group memory sharding, so 8–16 GB
workers can hold it), **mode D for the cloud-API tier**, and keep A/C behind an explicit
`routing_privacy: "none" | "fanout:F"` field in the signed plan so receipts and the UI state the leak.

## 5. 2D scheduling (extension of `scheduler.rs`)

Today: `plan_pieces(layer_bytes, s)` → contiguous layer ranges; `plan_grid` fills `grid[party][piece]`
with each operator confined to one party (I1, enforced again by the exposure ledger).

| Change | Detail |
|---|---|
| Cell id | `Cell { layers: (a, b), group: Shared \| Experts(g) }` replaces `(usize, usize)` ranges; `Cand.warm: Vec<Cell>` |
| Planner | `plan_cells(shared_bytes[l], expert_bytes[l][e], s_layers, groups)`: first split layers with the existing DP (`plan_pieces`) on shared+expert bytes, then split each layer range's experts into `G` contiguous groups so `need(bytes) ≤ worker mem`; G chosen as the smallest that fits (same "fewest machines" rule as `plan`) |
| Grid | `grid[party][cell]`; `plan_grid` / `fill_open` unchanged in logic — the I1 rule is per party, and an operator may hold many cells **of one party** (same share slot) |
| Spares | per cell kind (an expert-group spare must fit the largest group) |
| Mode B accounting | every expert cell gets traffic every token → load is uniform, no hot experts |
| Mode A/C/D | expert-cell load follows routing; replicate hot groups only from **public calibration traffic** (never from user traffic statistics) |
| `kernel_layer_bytes` | read `expert` regions from the manifest (tensor name `layers.{l}.experts.{e}.*`) |

Example (estimate): Qwen3-30B-A3B, 60.4 GB/party, 8 GB workers (`need` ≈ bytes + 10% + 256 MiB → ≈ 7 GB of
kernel): ≥ 9 cells per party, e.g. 3 layer ranges × (1 shared + 2 expert groups) = 9; 27 workers for 3 parties,
from ≥ 3 operators.

## 6. Verification

- Each expert call is a covered `Linear` (Freivalds `rᵀy = (rᵀW)x`); the client precomputes `rᵀW` per expert
  (R3.6 cache: per expert `rᵀW` has cols(gu) + cols(down) = 2048 + 768 field elements, so 128 × 48 × 2816 × 8 B
  ≈ **138 MB per secret set** (*estimate*); it scales with E, not with k, and sets are single-use).
- Mode B down round: the holder returns `Σ_{e∈group} D_e·[p_e m_e]` (one 2048-vector). It is one block-row linear
  map `[D_1 … D_{E/G}]` applied to the concatenated input, so Freivalds applies unchanged.
- Router and top-k on the client: no check needed.

## 7. Open items

- Routing-inversion attack in `ATTACKS.md` (measure how much a holder learns under A and C).
- Freivalds-vector memory for E = 128 (≈ 138 MB per set, above) and the full-kernel pass needed to compute each set (60 GB/party) — streamed multi-set computation (`ss.rs::freivalds_sets`) is mandatory.
- Expert-group placement and I1: unchanged (cells of one party may share an operator; never across parties).
