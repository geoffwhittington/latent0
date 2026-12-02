# Plan DAG: one signed execution plan for LLMs, VLMs, diffusion and decision models

> **Implemented 2026-11-21 (without the DAG refactor):**
> * **VLM (SmolVLM-256M):** the vision encoder and connector run on the client, so they are
>   private by construction. The text decoder runs on untrusted workers like any model.
>   Evidence: `crates/latent0-engine/tests/vlm.rs`, `results/vlm_runs/`.
> * **MoE option B (GraniteMoE).** Evidence: `crates/latent0-engine/tests/moe.rs`.
>
> Outsourcing the vision tower's linear maps is still uncovered (the §2 coverage table
> applies).

Status: **design** (R1.3 / R1.4 / R2 / R7 / "Generation readiness"). The signed DAG itself is not implemented (see the note above for what runs today).
Grounded in: `crates/latent0-registry/src/manifest.rs` (`ExecutionPlan`, `PlanOp`, `execution_plan`,
`op_tensors`, `register_stream`), `crates/latent0-worker/src/worker.rs` (op dispatch),
`ckks/src/full.rs` (client-side attention/norms), `ckks/src/ss.rs` (rounds, Freivalds), `models.json`.

This is **not** an encryption system and nothing below makes a cryptographic claim. Privacy statements are
of the form "worker sees one Shamir share of X"; the threshold assumption (no t+1 colluding trust domains)
and every metadata leak still apply.

## 0. The rule this document is built around

**A declarative DAG does not make an operator private or verifiable.** Writing `Conv2d`, `Attention`,
`MoERouter` or `DenoiseStep` into a signed plan only says *what* is computed. Shamir + Freivalds covers an
operator only if **the outsourced part is a public-weight linear map applied to a secret-shared input**
(`y_i = W·x_i mod p`, checked by `rᵀy = (rᵀW)·x`). Everything else is either (a) done by the trusted client
in plaintext, or (b) uncovered until a new protocol exists (R4 MPC).

**Gate for any new primitive** (added to R1.6): a primitive may be referenced by a plan the worker accepts only
when its row in §2 states, *and a test demonstrates*:
1. **Privacy:** exactly what each worker receives (one share slot, never two; I1), and what the request
   metadata (shape, count, timing, routing) reveals;
2. **Verification:** which equation the client checks on every outsourced output, and its soundness
   (1/p per check for Freivalds over F_p, p = 2⁶¹−1);
3. **Exactness:** an integer headroom bound (`|W|·cols` limb bound) so the reconstruction is exact.
A primitive with an empty cell is `uncovered` and the registry refuses to sign a plan that outsources it.

## 1. Today (what the DAG must reproduce bit-for-bit)

| Item | Current code | Shape |
|---|---|---|
| Plan | `ExecutionPlan { schema: "latent0.plan.v1", protocol, fused_rounds, ops: [PlanOp] }` | flat list |
| Op | `PlanOp { layer, op, name, inputs: [String], tensors: [String], output: String }` | `inputs`/`output` are human-readable strings (`"rmsnorm(h)"`, `"[down·m \| (qkv'·down)·m + qkv'·h]"`), never parsed |
| Tensors | `layers.{l}.{qkv,o,gu,down,fused_gu_o,fused_qkvnext_down}`, `lm_head` | `tensor_name(layer, index, nl)` |
| Op ids | `(layer, op)`: 0 qkv, 1 o, 2 gu, 3 down, 4 round_a, 5 round_b; `layer == nl` → lm_head | hard-coded in `op_tensors`, worker dispatch (`tensors.len() == 1` or `== 3` split-cols) |
| Client loop | `full.rs::forward_fused` / `forward` — embed, per layer: RMSNorm → QKV round → RoPE + softmax(QKᵀ)V **on the client** → round A → SiLU⊙ → round B, then LM head | hard-coded Llama/Qwen2 decoder |
| Digest | `execution_plan_digest = sha256(canonical(plan))`, inside the signed manifest | |

Consequences: the worker only knows two op shapes (one tensor; three tensors `[A x₁ | B x₁ + C x₂]`).
The client loop, not the plan, decides which non-linear steps run between rounds.

## 2. Primitive catalogue and coverage

`W` = public weight, `x` = activation (secret), `[x]` = Shamir shares, `C` = client (trusted, plaintext).

### 2.1 Worker-outsourced linear maps (Freivalds-checkable)

| Primitive | What is outsourced | Privacy argument | Verification | Still missing | Status |
|---|---|---|---|---|---|
| `Linear{W, bias?}` | `y_i = W·[x]_i` per party; bias added by C after reconstruction | worker sees one share of x; W public | Freivalds `rᵀy = (rᵀW)x` on reconstruction (+ per party in full-reply mode); exact limb kernel | nothing (this is today's kernel) | **covered** |
| `FusedLinear` `[x₁\|x₂] → [A x₁ \| B x₁ + C x₂]` | today's round A/B | same as Linear (it is one block matrix) | Freivalds on the block matrix | generalise from 3 hard-coded tensors to any block layout | **covered** (Llama/Qwen2 only) |
| `Conv2d` as im2col·Linear | `W_conv (C_out × C_in·k²)` times im2col patches of `[x]` | im2col is a public re-indexing of shares, so done by C **or** by the worker on its share (linear) — same one-share exposure | Freivalds on the im2col matrix product (rᵀW precomputed per kernel) | im2col on worker (bytes ×k² if C does it), stride/dilation/groups, headroom bound for k²·C_in cols, tests | **partial** (math covered, no code) |
| `PatchEmbed` (conv, stride = kernel) | `W·patch` per patch (non-overlapping, so im2col is a reshape) | as Linear; patch count = image size metadata | Freivalds | code + tests | **partial** |
| Attention **projections** (Q/K/V/O, cross-attn Q from one stream, K/V from another) | Linear on `[x]` | as Linear | Freivalds | `CrossAttnProj` multi-input node | **covered** (self-attn); **partial** (cross-attn) |
| Attention **score/value products** `QKᵀ`, `softmax·V` | **nothing — run by C in plaintext** (`full.rs::Session::attend`, client KV cache) | not outsourced, so no exposure; cost: C holds the KV cache (229 MB / 1k tokens for 7B, `results/model-scaling-analysis.md`) | none needed (trusted C) | — | **covered by not outsourcing** |
| Attention score/value products **outsourced** | would be `[Q]·[K]ᵀ`: **share × share**, not a public-weight linear map | needs Beaver triples / degree reduction (MPC, R4) | **Freivalds does not apply as-is**: there is no public `W` whose `rᵀW` the client can precompute; checking `C = A·B` with both factors secret needs MAC'd shares or replicated cross-checks (R4.1) | the whole protocol | **uncovered** |
| `MoE` expert FFN | Linear per expert on `[x]` | weights covered; **which experts are called leaks token information** (see `docs/MOE_SHARDING.md`) | Freivalds per expert call | routing-privacy policy | **partial** |
| `MoERouter` logits `R·x` | Linear (a 2048→128 map for Qwen3-30B-A3B) | as Linear; top-k on C | Freivalds | top-k is a C step; the *consequence* (expert selection) leaks unless the plan forces fixed fan-out | **partial** |
| `Embedding` lookup | **not outsourced**: C holds the table (tied LM head models) | — | — | — | covered (client) |
| `LMHead` | Linear (or C-side for tied heads: `Session::local_lm_head`) | as Linear | Freivalds | — | **covered** |
| Timestep / class embedding MLP | Linear on a *public-or-secret* scalar embedding | if the timestep is secret, the sinusoid is computed by C, then Linear | Freivalds | code | **partial** |
| `GroupConv`/depthwise | block-diagonal Linear | as Linear | Freivalds (block-diagonal rᵀW) | code; tiny matrices → round overhead dominates | **partial** |

### 2.2 Client-side non-linear catalogue (`ckks/src/nonlinear.rs`, R1.2)

Run by C on the reconstructed plaintext. No worker exposure; cost is C CPU and **one round boundary each**
(the client must see the value before the next outsourced map).

| Op | Notes for the DAG | Status |
|---|---|---|
| RMSNorm | gain folded into the next reader's W at registration (as today); C applies the scalar 1/rms *after* the product (linear in x, so it commutes) | covered (Llama/Qwen2) |
| LayerNorm | mean subtraction is linear → can be folded into W as `W(I − 11ᵀ/d)`; bias added by C | partial |
| GroupNorm | per-group statistics on C | uncovered (code) |
| SiLU / GELU (exact, tanh) / SiLU⊙ (SwiGLU) | C | covered (SiLU) / partial |
| Softmax (attention, router top-k) | C | covered |
| RoPE / 2D-RoPE / M-RoPE (Qwen2-VL) / learned positions | C, applied to reconstructed Q/K | covered (1D RoPE) |
| Sampler (greedy, temperature, top-p), diffusion scheduler step (DDIM/Euler/flow) | C | covered (greedy) / uncovered (diffusion) |
| Action head / CEM selection / value argmax (R7) | C | uncovered (code) |

### 2.3 Not expressible without R4

Worker-side non-linear evaluation, share×share products (outsourced attention scores, gated linear units
computed off-client), oblivious expert routing. The DAG reserves `kind: "mpc"` for these; the registry refuses
to sign it until R4 defines the check (MAC'd shares / replicated cross-checks).

## 3. Schema sketch (`latent0.plan.v2`)

Typed, parsed, signed; still canonical JSON digested into `execution_plan_digest`.

```jsonc
{
  "schema": "latent0.plan.v2",
  "protocol": "latent0-ss/3",
  "components": [                          // R1.4: one entry per weight bundle
    {"id": "lm", "family": "qwen2", "tensors_prefix": "", "source_files": ["model.safetensors"]}
  ],
  "stages": [                              // ordered; a stage = a typed subgraph with a repeat count
    {"id": "embed",  "kind": "client", "op": "embedding", "component": "lm",
     "out": ["h"]},
    {"id": "block",  "kind": "repeat", "count": 24, "var": "l", "fused_rounds": true,
     "body": [
       {"id": "qkv",     "kind": "linear", "tensors": ["layers.{l}.qkv"], "in": ["rmsnorm(h)"], "out": ["qkv"],
        "only_if": "l == 0"},              // layer 0's QKV; later layers get it from round_b(l-1)
       {"id": "attn",    "kind": "client", "op": "rope+causal_softmax_attention", "in": ["qkv"], "out": ["attn"]},
       {"id": "round_a", "kind": "linear", "layout": "[A x1 | B x1 + C x2]",
        "tensors": ["layers.{l}.o", "layers.{l}.fused_gu_o", "layers.{l}.gu"], "in": ["attn", "h"],
        "out": ["o", "gu"], "op_id": 4},
       {"id": "act",     "kind": "client", "op": "silu_mul", "in": ["gu"], "out": ["m"]},
       {"id": "round_b", "kind": "linear", "layout": "[A x1 | B x1 + C x2]",
        "tensors": ["layers.{l}.down", "layers.{l}.fused_qkvnext_down", "layers.{l+1}.qkv"],
        "in": ["m", "h"], "out": ["down", "qkv"], "op_id": 5, "only_if": "l + 1 < count"},
       {"id": "down",    "kind": "linear", "tensors": ["layers.{l}.down"], "in": ["m"], "out": ["down"],
        "op_id": 3, "only_if": "l + 1 == count"}
     ],
     "alt": {"prefill_plain": ["qkv","o","gu","down"]}},   // today's plain per-layer ops under the same tensors
    {"id": "lm_head", "kind": "linear", "tensors": ["lm_head"], "in": ["rmsnorm(h)"], "out": ["logits"]},
    {"id": "sample",  "kind": "client", "op": "greedy", "in": ["logits"], "out": ["token"]}
  ],
  "loops": [{"id": "decode", "over": ["block", "lm_head", "sample"], "until": "stop_token|max_new"}]
}
```

Rules:
- `kind ∈ {linear, client, repeat, mpc}`; `linear` nodes are the **only** nodes a worker executes; each carries
  the tensors whose `rᵀW` the client precomputes (R3.6 cache keyed by tensor digest).
- `layout` is one of a closed set (`"x"`, `"[A x1 | B x1 + C x2]"`, `"im2col(k,s,p,d)"`, `"block_diag(g)"`) so
  the worker never interprets arbitrary expressions.
- `count`/`var`/`only_if` are a tiny integer expression language (`l`, `+`, `-`, `==`, `<`). Unrolled by the
  registry at signing time into the **flat op list** that workers and receipts use (§5), so the worker code
  path stays a lookup.
- Receipts name `stage.node[l]` (`"block.round_a[3]"`) instead of `layer.3.round_a` (R1.6).

### 3.1 Other model classes (stage skeletons)

| Class | Stages | Rounds per pass (client-aided) | Notes |
|---|---|---|---|
| LLM (today) | embed → block×N → lm_head → sample | 2N+2 (fused) / 4N+2 | measured: 62 rounds for SmolLM2-135M |
| VLM (Qwen2.5-VL, SmolVLM) | vision_encoder(patch_embed → vit_block×M → merger) → projector → llm(embed ⊕ image tokens → block×N → lm_head) | local encoder: same as LLM; private encoder: +2M+2 once per image, **all patches in one round** (R2.4) | encoder default is local (R2.2) |
| Diffusion (DiT/UNet) | text_encoder → [denoise_step: dit_block×K → scheduler_step]×T → vae_decoder | (2K+1)·T + encoder + VAE; T = 20–50 | client-aided is impractical over WAN (rounds × T); needs R4 (worker-side MPC) — design only |
| Decision / world model (V-JEPA 2-AC) | state_encoder (ViT) → predictor_rollout×H (action-conditioned blocks) → policy/value head (C) | encoder once + H·(2K) rounds; N candidates batched per round (R7.3) | rounds independent of N |

## 4. Privacy implication per stage type

| Stage type | Worker sees | Metadata leaked (beyond today's "model, length, timing") |
|---|---|---|
| Text decoder block | one share per round | token count, pass count (spec decoding: ≤ tokens) |
| Vision encoder (private mode) | one share of patch embeddings | **image size / patch count** (pad to a fixed resolution bucket), image count per request |
| Projector / merger | one share | as above |
| Image tokens in LLM prefill | one share | number of image tokens (= image size bucket) |
| Diffusion denoise_step | one share per step | **number of steps T, guidance on/off (batch 2 vs 1)**, resolution; pad to fixed T and always run CFG width 2 |
| VAE decoder (conv) | one share | output resolution |
| MoE expert call | one share | **which experts per token** unless fan-out is fixed → see MOE_SHARDING.md |
| Predictor rollout (R7) | one share of N×H state/action rows | N and H (fix them per product tier) |
| Client-side ops (all) | nothing | timing between rounds (C work must not depend on data: the spec-decoding rule) |

## 5. Migration from the hard-coded decoder loop

| Step | Change | Backward compatibility check |
|---|---|---|
| M1 | Add `plan.v2` types to `latent0-registry` beside v1; `execution_plan_v2(arch)` produces the Llama/Qwen2 DAG of §3 | **Unrolling v2 must yield exactly today's v1 `ops` list** (same `(layer, op, name, tensors)`); unit test compares against `execution_plan(nl, fused)` for 135M/0.5B/7B, fused and unfused |
| M2 | Manifest carries `execution_plan` (v1, flattened) **and** `plan_dag` (v2); both digested and signed | kernel tensor digests and shard digests **unchanged** (tensors are not re-cut); only the manifest/plan digest changes → record in the PLAN Log as R1.3 requires |
| M3 | Worker dispatch reads `layout` from the flattened op instead of `tensors.len() == 3` | existing `verified` / `sharding` / `bandwidth` suites unchanged |
| M4 | Client `full.rs` gets an interpreter: walk stages, call `client` ops from `nonlinear.rs`, send `linear` ops as rounds; keep `forward_fused` as the reference and compare outputs bit-for-bit on SmolLM2-135M and Qwen2.5-0.5B | same tokens and same receipts count |
| M5 | Second architecture through the DAG only (ViT block, R1 gate) | no Llama-specific code touched |
| M6 | Remove v1 once all clients/workers speak v2 (`PROTOCOL` bump to `latent0-ss/4`, refused at LOAD like today's v3 bump) | — |

## 6. `models.json`: `verification.components` per stage

Today every verified entry has `"components": ["language_decoder", "attention", "mlp"]` and unverified entries
have `[]`. Proposed: one object per **stage**, with the coverage status from §2, so the catalogue cannot claim
more than the plan covers.

```jsonc
"verification": {
  "protocol": "latent0-ss/3",
  "required": true,
  "components": [
    {"stage": "embed",   "where": "client",  "status": "covered"},
    {"stage": "block",   "where": "workers", "ops": ["linear"], "check": "freivalds", "status": "covered",
     "client_ops": ["rmsnorm", "rope", "attention_scores", "silu_mul"]},
    {"stage": "lm_head", "where": "workers|client", "check": "freivalds", "status": "covered"}
  ]
}
// Qwen2.5-VL (target after R2):
//  {"stage":"vision_encoder","where":"client","status":"covered","private_mode":"partial"},
//  {"stage":"block", ... "status":"covered"}
// Qwen3-30B-A3B:
//  {"stage":"block","ops":["linear","moe"],"check":"freivalds","status":"partial",
//   "leak":"expert_routing","policy":"all_experts|fixed_fanout:F"}
```

`scripts/validate-catalog.py` should reject `"verified": true` in `capabilities` unless every component is
`covered`.
