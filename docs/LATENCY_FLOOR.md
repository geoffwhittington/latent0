# Latency floor of the private-inference architecture (secret-sharing tier)

Date: 2026-11-25. Read-only investigation, so no code was changed. This is not an encryption system. Privacy statements
assume the threshold model (Shamir t=2/n=3, non-colluding workers).

Labels:
- **[M]** measured, with the file cited.
- **[E]** estimate, with the formula or derivation shown. The calculator is reproduced in the appendix.
- **[P]** published figure from someone else's paper, not reproduced here.
- **[C]** read from the code (file:line or symbol).

## TL;DR

1. **Round floor.** With the current protocol, a forward pass makes **R = 2L+1 sequential client↔worker rounds**
   with fused weights, or **R = 2L** with attention on the API (unfused and MoE models). Every layer has two
   nonlinear points that the client must evaluate: softmax attention (q·Kᵀ against the plaintext KV cache) and
   SiLU(g)·u. Linear secret sharing cannot evaluate them on non-communicating workers. **2 rounds/layer is the
   floor for "outsource everything linear"**, and fused mode already reaches it. Getting below it requires
   either (a) the trusted client computing whole linear segments itself (hybrid placement, see 3a) or
   (b) workers talking to each other (MPC, R4). No other merge preserves privacy and Freivalds.
2. **Formula.** `tok/s ≤ T / (R·(RTT_near + ~0.6 ms) + C_near(w) + B(w)/BW + C_api)`
   - T: tokens accepted per pass. w: pass width.
   - C_near: compute of the full-share (critical-path) worker. It is **linear in w**, because the exact field
     kernel is compute-bound.
   - B/BW: bytes on the API↔near-worker link.

   Thanks to precompute, the far seed parties need throughput but do not set latency.
3. **The online critical path holds a full-size matmul.** With precompute, the near worker computes
   `W·(x + 3(f(2)−f(1)))`. That has the same size as the plaintext `W·x` but runs in a 61-bit exact limb kernel,
   which is slower than plaintext. **On equal hardware the network cannot beat the trusted client computing the
   same op itself.** For single-stream latency it wins only when the client lacks the RAM or memory bandwidth
   for the model and nearby workers provide more of it.
4. **What is achievable with today's architecture, best-case tuning [E].** Assumptions: near worker ≤1 ms away
   with a GPU, precompute working, T≈4.

   | Model | Best case |
   |---|---|
   | SmolLM2-135M | ≈30 tok/s |
   | Qwen2.5-7B | ≈20–33 tok/s at 1 ms, ≈10–12 at 5 ms, ≈3 at 20 ms |
   | Qwen2.5-72B | ≈6–10 tok/s at 1 ms (limited by link bandwidth), ≈3.5 at 5 ms, ≈1 at 20 ms |
   | GLM-5.3 (744B MoE), private experts | **≤1 tok/s on a 10 Gbit/s link** (≈0.7 GB of shares per pass-width unit), ≈4 tok/s at 100 Gbit/s |

   With every worker on a WAN (≥20 ms to the nearest one), every model class stays at ≈0.1–3 tok/s, and that
   limit is fundamental.
5. **What reaching "usable" requires.**
   - A full-share worker co-located with the API (RTT ≤ 5 ms, ideally same-DC ≤ 1 ms).
   - Precompute extended to sliced parties and n=4 (today it needs `n == 3 && slices == 1 && !mac`
     [C] `ss.rs` `Prefetch` init).
   - An exact kernel whose cost does not grow with pass width (the int8 tensor-core design, not built).
   - A hybrid policy that keeps on the client any op it computes faster than a round trip.

   Worker-side MPC (R4) is **not** a latency lever. Published 3PC/2PC systems take 27 s to 5 min per token at 7B
   on a LAN.

## 0. Measured anchors

| Quantity | Value | Source |
|---|---|---|
| Hosted, 135M, 4 workers, 150 ms simulated reply lag, **all far**: 32 tokens | 74.2 s wall, TTFT 25.0 s, decode **1.59 s/tok (0.63 tok/s)** | [M] `results/latency_runs/A.json` |
| Same with **one near worker** | 7.76 s / 6.67 s wall, TTFT 3.25 / 3.04 s, decode **0.145 / 0.117 s/tok (6.9 / 8.5 tok/s)** | [M] `results/latency_runs/B1.json`, `B2.json` |
| Same runs, 172-token prompt, 1 token | 30.1 / 31.3 / 30.8 s in A / B1 / B2 | [M] same files: prefill does **not** improve with a near worker, so it is compute-bound on the shared laptop (not diagnosed further) |
| Same runs, 4-request burst | A: 12 → 42 s (serialised); B: 1.6–3.9 s | [M] same files |
| Near worker, width 1, precompute on: 31 passes, 1952 rounds | 4.34 s decode round wall → **2.3 ms/round**, 6.75 tok/s | [M] `results/precompute_runs/v4-on-2-off.json` |
| Near worker, self-draft width 7: 6 passes, T = 4.57, α = 0.84 | decode round wall 2.62 s over 366 rounds → **7.1 ms/round**, 9.6 tok/s | [M] `v4-on-3-auto.json` (worker compute grows with width) |
| Client self-draft (INT8 plaintext 135M on the laptop) | **10.7 ms per token** (`draft_step_s`) | [M] `v4-on-3-auto.json`. The client runs the whole target in plaintext ~40× faster than the verified network pass (61 × 7.1 ms ≈ 433 ms) |
| Localhost round floor | 1.6 ms/round: ≈1.0 ms worker compute + 0.37 ms network/straggler + 0.25 ms protocol CPU | [M] `docs/PROTOCOL_FLOW.md` §2 |
| Exact CPU kernel | 9.3 G weight·tokens/s on 2 laptop threads, **flat over width 1–16** (compute-bound) | [M] `results/scaling-estimates.md` |
| Speculative acceptance, 135M self-draft | 9.4–9.6 tok/pass at width 11–17 (83–90%); 8.0 at width 13 on a second prompt; prompt lookup 1.24 | [M] `results/speculative-auto.md` |
| Fixed k=3 neural draft | 2.2–2.3× at 50 ms (360M, 1.5B), 1.28× for 7B (compute-bound) | [M] cited in `docs/NETWORK_PERFORMANCE_ROADMAP.md` §1 |
| Wire bytes per token, 135M width 1 | ≈0.77 MB up, ≈2.6 MB down (3 parties) | [M] `docs/PROTOCOL_FLOW.md` §2. The byte model in §3 reproduces 0.7 / 0.8 MB on the critical path |

A's decode figure implies ≈5.8 tokens per pass (61 × 0.15 s ÷ 1.59 s) [E]. A's first requests (16–23 s for one
token) include cold session setup and an unlearned round map: precompute only starts once the per-model round
sequence is known [C] `pre_top_up`.

## 1. How many sequential rounds, and why

### 1.1 What forces a client step [C]

`full.rs::forward_fused` runs one layer as:

```
QKV_l → [attention: RoPE, q·Kᵀ over the client's plaintext KV cache, softmax, ·V]   ← nonlinear (client)
      → O_l → (+residual, RMSNorm)                                                  ← linear up to a scalar 1/r
      → GU_l → [SiLU(g)·u, MoE gating]                                              ← nonlinear (client)
      → down_l → (+residual, RMSNorm) → QKV_{l+1}                                    ← linear up to 1/r
```

- RMSNorm is a per-vector scalar. The client applies 1/r after reconstruction, so `[O_l, GU_l]` fuse into one
  round (`round_a`, op 4). So do `[down_l, QKV_{l+1}]` (`round_b`, op 5), using the product matrices `W_gu·W_o`
  and `W_qkv·W_d`.
- Every pair of adjacent linear segments is separated by attention or by SiLU. A product of two secret values
  (q·k, SiLU(g)·u, or any polynomial approximation of exp/SiLU) cannot be computed locally on additive or Shamir
  shares. It needs either the plaintext party (the client) or an interactive multiplication between the workers.
- So a pass has exactly two linear segments per layer:
  - S1 = {O_l, GU_l}
  - S2 = {down_l, QKV_{l+1}}
- **Rounds per pass = number of outsourced segments.**
  - Fused: 2L−1 segment rounds, plus QKV of layer 0 and down of layer L−1, giving **2L+1** (61 for 135M).
    The LM head is local.
  - Attention on the API (`LocalAttention`): QKV and O are client-side, so S1 = {GU}, S2 = {down}, giving
    **2L** (56 for 7B, 160 for 72B, 156 for GLM-5.3).
- Every round's input depends on the previous round's output, so rounds are strictly serial within one token.
  Autoregression makes them serial across tokens too. Speculative passes turn tokens into width rather than
  depth.

### 1.2 Can rounds be merged further without weakening privacy or verification?

| Idea | Verdict |
|---|---|
| Merge S1 and S2 of the same layer | **No.** SiLU sits between them. |
| Merge S2_l with S1_{l+1} | **No.** Attention sits between them, and it needs q and the plaintext KV cache. Computing q·Kᵀ on workers needs K shared (a product of two secrets, so interaction) or K in the clear (a leak). |
| Move the first and last op to the client | **Yes.** QKV of layer 0 has embedding input; down of layer L−1 feeds the local head. That gives 2L−1 rounds (−3%, `PROTOCOL_FLOW.md` item 7). Neutral for privacy and verification, since nothing is outsourced. |
| Pipeline rounds of one token | **No.** Data dependence. |
| Batch tokens of one sequence (speculation, prefill) | **Yes**, as width rather than rounds. This is lever 3b. |
| Keep a whole segment on the client (hybrid) | **Yes.** It removes that round. 1 round/layer if the client computes every S2 = {down_l, QKV_{l+1}} (≈37% of dense weights, see 3a). 0 rounds = fully local. Privacy improves (workers see less), and verification is unaffected because the trusted client needs none. **The placement must be fixed per session or model**, as width is today (`spec.rs`), so the pattern of rounds reveals nothing. |
| Worker↔worker MPC for the nonlinear ops (R4) | Possible. It moves rounds to worker links, needs MAC'd or replicated integrity beyond Freivalds, and costs more rounds in total (see 3c). |
| Polynomial nonlinearities evaluated by the client "in one shot" | Not possible: the client must see the reconstructed value to apply a nonlinearity. |

**Conclusion: 2 rounds/layer is the floor while every linear op is outsourced.** Fused mode is at it. The
2L-round local-attention mode is at it as well, with fewer worker weights.

## 2. The resulting floor

```
tok/s ≤ T / (R·RTT_nearest)                               (pure latency floor)
tok/s ≈ T / (R·(RTT_near + o) + C_near(w) + B(w)/BW + C_api + (w−1)·t_draft)
```

- o ≈ 0.6 ms of protocol CPU per round [M]
- C_near(w) = W_tok·w / K_near (exact kernel, linear in w)
- B(w) = critical-path bytes per pass (§3, byte table)
- C_api = local attention projections, Freivalds, and drafting

### 2.1 Pure latency floor, T / (R·RTT), tok/s [E]

R: 135M = 61 (fused), 7B = 56, 72B = 160, GLM-5.3 = 156 (attention on the API).

| Model (R) | T | 1 ms | 5 ms | 20 ms | 60 ms | 150 ms |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M (61) | 1 | 16.4 | 3.3 | 0.82 | 0.27 | 0.11 |
| | 4 | 65.6 | 13.1 | 3.3 | 1.09 | 0.44 |
| | 10 | 164 | 32.8 | 8.2 | 2.7 | 1.09 |
| Qwen2.5-7B (56) | 1 | 17.9 | 3.6 | 0.89 | 0.30 | 0.12 |
| | 4 | 71.4 | 14.3 | 3.6 | 1.19 | 0.48 |
| | 10 | 179 | 35.7 | 8.9 | 3.0 | 1.19 |
| Qwen2.5-72B (160) | 1 | 6.3 | 1.25 | 0.31 | 0.10 | 0.04 |
| | 4 | 25.0 | 5.0 | 1.25 | 0.42 | 0.17 |
| | 10 | 62.5 | 12.5 | 3.1 | 1.04 | 0.42 |
| GLM-5.3 744B MoE (156) | 1 | 6.4 | 1.28 | 0.32 | 0.11 | 0.04 |
| | 4 | 25.6 | 5.1 | 1.28 | 0.43 | 0.17 |
| | 10 | 64.1 | 12.8 | 3.2 | 1.07 | 0.43 |

These are **upper bounds**: they ignore compute and bytes. Sanity check against the measurements: B2 (near worker
on loopback, effectively RTT ≈ 0) reached 8.5 tok/s instead of the "∞" this table would give, because on the
shared laptop compute is 2.3–7.1 ms/round [M]. A (150 ms) reached 0.63 tok/s at an implied T ≈ 5.8. The floor
for that is 5.8/(61 × 0.15) = 0.63 [E], a match.

### 2.2 Floor including compute and protocol overhead [E]

Assumptions:
- Width w = 8 at T = 4, or w = 1 at T = 1.
- The near party is sliced across enough devices to hold its weights. **Precompute does not support slicing
  today.**
- API attention on a 250 GB/s server CPU, draft 3 ms/token.
- Link bandwidth is **not** included here; see §3, bytes.

| Model | Near-party kernel | 1 ms | 5 ms | 20 ms | 60 ms | 150 ms |
|---|---|---:|---:|---:|---:|---:|
| 135M | RTX 4090 exact f32 (645 G/s) | 32.9 (10.2) | 11.0 (2.9) | 3.1 (0.8) | 1.1 | 0.43 |
| 7B | server CPU exact (120 G/s) | 8.1 (7.0) | 5.6 (2.7) | 2.6 (0.8) | 1.05 | 0.45 |
| 7B | RTX 4090 exact f32 | 21.3 (9.5) | 9.7 (3.0) | 3.2 (0.9) | 1.15 | 0.47 |
| 7B | H100 int8-TC exact (**not built**, 13 T/s) | 33.1 (10.4) | 11.6 (3.1) | 3.4 (0.9) | 1.17 | 0.47 |
| 72B | 8 × 4090 exact f32 per party | 8.6 (2.8) | 3.6 (1.0) | 1.1 (0.3) | 0.40 | 0.16 |
| 72B | 2 × H100 int8-TC per party | 10.2 (2.8) | 3.9 (1.0) | 1.2 (0.3) | 0.41 | 0.17 |
| GLM-5.3, private experts | 64 × 4090 per party | 8.3 (3.0) | 3.6 (1.0) | 1.2 (0.3) | 0.41 | 0.17 |
| GLM-5.3, private experts | 6 × H100 int8-TC per party | 9.6 (3.0) | 3.8 (1.1) | 1.2 (0.3) | 0.42 | 0.17 |

Cells show tok/s at T = 4, w = 8, with T = 1, w = 1 in brackets.

From about 20 ms upward every row converges on the latency floor of §2.1: hardware stops mattering.

## 3. Levers

### Bytes: a second floor for big models [E]

The critical path is the API↔near-worker link: the full share up and the compact reply down. The seed parties'
full 61-bit replies also cross the API's downlink, off the critical path, but they need throughput. Per unit of
width, local-attention layout (GU: d → 2I, down: I → d; 61 bits up, ≈41 bits down):

| Model | Up (critical) | Down (critical) | Seed replies down (throughput) | Critical bytes per pass at w=8 | Time at 10 Gbit/s / 100 Gbit/s |
|---|---:|---:|---:|---:|---:|
| 135M (fused) | 0.7 MB | 0.8 MB | 2.5 MB | 12 MB | 10 ms / 1 ms |
| 7B | 4.8 MB | 6.0 MB | 18.6 MB | 86 MB | 69 ms / 7 ms |
| 72B | 23 MB | 28 MB | 86 MB | 407 MB | **0.33 s** / 33 ms |
| GLM-5.3, private experts (every expert's activations, 2×256×2048 wide) | 305 MB | 411 MB | 1.27 GB | **5.7 GB** | **4.6 s** / 0.46 s |

- The 135M row reproduces the measured ≈0.77 MB up / 0.87 MB down per party [M].
- Adding these terms:
  - 72B at 1 ms falls to ≈5.6 tok/s on a 10 Gbit/s link (≈9.4 at 100 Gbit/s).
  - GLM-5.3 with private experts falls to **≈0.8 tok/s at 10 Gbit/s** (≈4.5 at 100 Gbit/s).
- `scripts/estimate-speed.py` and `results/scaling-estimates.md` leave out this term, so their 72B and MoE "setup D"
  numbers (10 and 5 tok/s) are optimistic.
- Shares are uniform field elements and do not compress (`NETWORK_PERFORMANCE_ROADMAP.md` W4). Only a smaller
  field (R3.1) or a smaller hidden width shrinks them.
- For private-expert MoE this floor is structural: hiding the routing means moving every expert's activations.

### 3a. Hybrid local/remote placement

**Rule.** Outsource a segment only if
`t_local(seg, w) > RTT_near + o + C_near(seg, w) + B(seg, w)/BW`.

Local decode is memory-bandwidth bound:
`t_local = max(bytes/BW_mem, 2·P·w/FLOPS)`. Up to the point where compute takes over, w ≈ 8 is nearly free.

Remote compute is the exact kernel, which grows linearly with w.

Local hardware assumed [E]:

| Device | Memory bandwidth (effective) | RAM | Compute |
|---|---|---|---|
| x86 laptop | 60 GB/s | 64 GB | 0.5 TFLOP/s |
| Apple M-Max | 300 GB/s | 128 GB | 10 TFLOP/s |
| Server CPU | 250 GB/s | 768 GB | 4 TFLOP/s |
| H100 | 2.5 TB/s | 80 GB | 400 TFLOP/s |
| 8 × H100 | 20 TB/s | 640 GB | 3.2 PFLOP/s |

**Fully local plaintext decode [E].** Cells show tok/s at T = 1, w = 1 and at T = 4, w = 8, for bf16 weights and
for q4 weights. "—" means the model does not fit.

| Model | Laptop | M-Max | Server CPU | 1 × H100 | 8 × H100 |
|---|---|---|---|---|---|
| 135M | ≥94 tok/s **[M]** INT8 at width 1 (the bandwidth model gives hundreds; small models are overhead-bound) | ↑ | ↑ | ↑ | ↑ |
| 7B | bf16 3.9 / 14 · q4 16 / 16 | 20 / 71 · 79 / 282 | 16 / 59 · 66 / 132 | 165 / 587 | — |
| 72B | — · q4 1.5 / 1.7 | — · q4 7.4 / 30 | bf16 1.7 / 6.1 · q4 6.9 / 14 | — · q4 61 / 246 | 138 / 491 |
| GLM-5.3 (≈40B active; the union of experts across w=8 is ≈7× top-8) | — | — | q4 ≈11 / 8 | — | q4 ≈890 / 670 |

**Break-even RTT [E].** This is the RTT below which the remote pass beats the local pass, at w = 8. The near
party is a 4090 running the exact kernel, or an H100 running the int8-TC kernel.

| Model | Laptop | M-Max | Server CPU | GPU client |
|---|---|---|---|---|
| 135M | never | never | never | never |
| 7B | bf16 2.2–3.4 ms, q4 2.0–3.2 ms | never | never | never |
| 72B | q4 **≈13 ms** (bf16 does not fit) | never (q4) | bf16 1.7–2.2 ms; q4 never to 0.4 ms | never |
| GLM-5.3 | does not fit | does not fit | q4 ≈1.0–1.4 ms | never (8 × H100) |

The break-even figures leave out link bytes. With bytes included the network does worse still, which pushes 72B
and GLM further toward "never".

**Partial hybrid: 1 round per layer.** The client computes every S2 = {down_l, QKV_{l+1}} and outsources S1 =
{O_l, GU_l}. The client share of dense weights is:
- 7B: (67.9 + 16.5)/233 M per layer = **36%**
- 72B: 326/877 M = **37%**

This halves R (2L → L+1).
- 7B on a server CPU at 5 ms RTT: the pass goes from 0.39 s to ≈0.23 s (1.7×). Fully local is still faster, at
  0.06 s.
- For MoE, the client running the down step of the **routed** experts in plaintext (it already sees the routing)
  replaces the all-experts private down round. That is a large saving, but it needs the client to hold every
  expert (417 GB at q4 for GLM-5.3).

**What this means.**
- **The trusted client's own hardware sets the ceiling on single-stream latency.**
- The hosted API is a server: it holds the public weights and already runs the 135M target in plaintext as its
  self-draft. For it, the network is **never faster** at 135M or 7B. At 72B and MoE sizes the network is faster
  only at ≤ 1–2 ms RTT, and then only against a CPU API.
- The network's real value is elsewhere:
  - **(i) Aggregate throughput / API cost offload.** The API does O(d·context) attention, Freivalds and drafting
    per token, while volunteers do the O(params) matmuls. Concurrent sessions per worker are already
    2.48× [M]; the quorum is > 90% idle at 50 ms [M].
  - **(ii) Capacity.** A user's laptop cannot hold 72B or MoE weights at useful bandwidth. For it the network wins
    below a ≈13 ms RTT at 72B.
- Single-stream latency is a reason to use the network only for **big models on capacity-limited trusted
  clients, with metro-local workers**.

### 3b. More tokens per pass

- **Measured here [M]:**
  - Self-draft (the client runs the target itself in INT8): T = 9.4–9.6 at width 11–17 (α = 0.83–0.90), and
    T = 4.6 at width 7.
  - Prompt lookup: T = 1.24.
  - k=3 neural draft: 2.2–2.3×.
  - **Self-draft is only possible because the client can run the whole model**, which is also the case where
    §3a says to skip the network. It is gated to targets ≤ 2.5 GB f32 [C] `spec.rs::SELF_DRAFT_MAX_F32_BYTES`.
- **Realistic for 7B–70B targets [P/E]:**

  | Draft method | Tokens per pass |
  |---|---|
  | Paired small draft (e.g. Qwen2.5-0.5B for 72B) | ≈2.5–3.5 |
  | EAGLE-2/3-style tree heads | ≈3.5–5 on chat, at temperature 0 |
  | Medusa | ≈2–3 |
  | Native MTP (DeepSeek-V3 / GLM, 1 extra token, ≈85–90% acceptance) | ≈1.8; up to ≈2.5 with chained MTP |
  | Lookahead / Jacobi | 1.2–1.5× (`NETWORK_PERFORMANCE_ROADMAP.md` W3) |

  T ≈ 10 needs a draft that nearly is the target. Plan on **T ≈ 3–5**.
- **Cost here:** the exact kernel is compute-bound and flat per weight·token [M], so a width-w pass costs w× the
  near worker's compute. 135M: 2.3 → 7.1 ms/round from width 1 to 7 [M]. In the RTT-bound regime width is
  nearly free; near a co-located worker it is not. To make wide passes cheap, an int8 tensor-core exact kernel
  (memory-bound up to w ≈ 8) is needed.
- **Privacy:** fixed width per session (`spec.rs`) leaks only the pass count. Verification is unchanged.

### 3c. Worker-side MPC (R4): published per-token latencies [P]

| System | Setting | Model | Reported latency |
|---|---|---|---|
| CipherGPT (2PC) | — | GPT-2 117M | ≈25 min/token (third-party table) |
| PUMA (3PC replicated SS, SPU) | LAN | LLaMA-7B | ≈5 min/token (≈200 s in a survey) |
| PUMA | LAN | GPT-2 base | ≈15 s |
| Sigma / GPU-MPC (2PC FSS, trusted dealer, GPUs) | LAN | GPT-2 | ≈1.6 s/token |
| Sigma / GPU-MPC | LAN | Llama2-7B | **≈27 s/token** |
| Sigma / GPU-MPC | LAN | Llama2-13B | ≈44 s/token |

- The dealer material for Sigma is ≈2 GB per token at 7B.
- BOLT and Iron (2PC HE+MPC) are encoder-only. Iron needs 281 GB of communication and 216 min for BERT-base on a
  WAN (100 Mbit/s, 80 ms). BOLT is 4.8–9.5× faster. A third-party table gives ≈370 s LAN and ≈1500 s WAN for
  BOLT. BumbleBee (NDSS'25) is ≈3× faster than BOLT.
- SecFormer reports ≈3.6× over PUMA on BERT.

Implications for Latent0 [E]:
- Each softmax, SiLU and rsqrt evaluated under MPC costs tens of worker↔worker rounds per layer, more than the 2
  client rounds it replaces.
- It helps only when the client is far (> 20–60 ms) while the workers are mutually co-located (≤ 0.2 ms). Even
  then the published state of the art is 2–3 orders of magnitude slower than the current near-worker
  client-aided path (≈0.1 s/token measured at 135M).
- Integrity needs MAC'd shares or replication, since Freivalds covers only the linear parts.
- **R4 is a "far thin client" feature, not a latency lever.** The hosted API can always sit next to the workers,
  so for hosted mode R4 adds nothing.

### 3d. Other levers

| Lever | Gain | Cost | Privacy / verification |
|---|---|---|---|
| **A near full-share worker co-located with the API** (precompute already makes the full-share party's RTT the round latency; far volunteers become seed parties) | The single largest lever: 150 ms → ~0 changes 0.63 → 8.5 tok/s [M] (A vs B2); 20 → 1 ms is ≈15× on the floor [E] | Someone must run near-region workers. Home volunteers can only be seed parties | Unchanged (t=2: the near worker plus any one seed party learn nothing; all three must collude). This concentrates the input-dependent share in one place, so who operates the near worker matters (it must be independent of the seed operators) |
| Extend precompute to **slices** and **n=4** (today `n==3 && slices==1 && !mac && !relay`) | Required before 72B and MoE (sliced parties) or the recommended t=2/n=4 get nearest-worker latency at all. Today they wait for the slowest worker every round | Engineering | Unchanged |
| Direct API↔worker links, or co-locating API and coordinator | Removes a relay leg: up to 2× RTT when the coordinator is off-path, ≈0.65 ms/round otherwise [E] (`PROTOCOL_FLOW.md` item 3, roadmap N2) | NAT traversal | Improves metadata privacy |
| Client-side first/last op | −2 rounds/pass (3%) [E] | Small | None |
| Pipelining across requests / concurrent sessions | Aggregate only: 2.48× at 4 sessions [M]; up to ≈1.8× per row with cross-request batching (N4) [E] | Scheduler | Batching weakens session isolation (roadmap N4) |
| Layer skipping / early exit | Not exact. Allowed only as a **draft** (LayerSkip-style self-speculation), where it is one more source of T | — | Using it as output would break "verified inference by model X" |
| KV / prefix reuse | TTFT only: short-chat prefill 4.6 → 1.7 s [M] (roadmap §1) | Done | Client-side, none |
| Warm links / manifest by digest | TTFT: 5–6 RTTs of setup per request (`PROTOCOL_FLOW.md` item 4) | Worker change | None |
| Receipt = signature only; per-token compact bits | 7–15% of down bytes [E] | Wire change | Allowed (per-reply receipts kept) |
| "Sparse online, dense offline" MoE (the near party computes only routed experts) | Removes most of the 5.7 GB/pass floor | — | **Leaks the routing to the near worker.** That weakens privacy and is a product decision, not allowed by default |

## 4. Verdict

**Current architecture, best-case tuning [E]**: precompute working on sliced parties, near worker in the API's
datacenter (≤ 1 ms), GPU near party, T ≈ 4, link ≥ 25 Gbit/s.

| Model class | All workers far (≥ 60 ms) | Near worker at 5 ms | Near worker at 1 ms | Trusted client alone (plaintext) |
|---|---|---|---|---|
| SmolLM2-135M | ~0.4–1 (0.63 **[M]** at 150 ms, T≈5.8) | ~11 | ~30 (8.5 **[M]** on a contended laptop) | ≥94 **[M]** (INT8, width 1) |
| Qwen2.5-7B | ~0.5–1.2 | ~10–12 | ~20–33 | 59 (server CPU, T=4) |
| Qwen2.5-72B | ~0.2–0.4 | ~3–3.5 | ~6–10 (link-bandwidth bound) | 6–14 (server CPU), 246 (1 × H100, q4) |
| GLM-5.3, private experts | ~0.2–0.4 | ~1–3 | ~1–4.5 (10–100 Gbit/s) | ~8–11 (server CPU, q4, 512+ GB RAM) |
| GLM-5.3, sparse (routing visible) | ~0.1–0.2: expert rounds cannot be precomputed and wait for the far parties | same | same | — |

**Fundamental.**
- With a client in the loop, `R·RTT_near/T` cannot be avoided, and R ≥ 2 per layer when everything linear is
  outsourced.
- With ≥ 20 ms to the nearest worker, no model reaches 10 tok/s (≤ 3.6 at T=4 for 7B, ≤ 1.3 for 72B), whatever
  the hardware. Even T = 10 gives only ≈8.9 and ≈3.1.
- **For a trusted client that can hold the model, the network never improves single-stream latency.** The
  critical path still has a full-size matmul, in a slower exact kernel.

**What is required for "usable".**
- **Small and medium models (≥ 10 tok/s)**:
  1. A full-share worker ≤ 5 ms from the API (same region; ≤ 1 ms for headroom). Far volunteers serve only as
     seed parties.
  2. T ≥ 4 drafting.
  3. A width-cheap exact kernel, or a GPU near party, so that w = 8 does not multiply compute.

  Alternatively, accept that for ≤ 7B the private network is a throughput and cost tool, and serve
  latency-sensitive requests from the trusted API itself (hybrid rule: when local is faster, compute locally).
- **70B class (≥ 3–5 tok/s)**:
  1. Everything above.
  2. Precompute extended to sliced parties.
  3. A GPU-sliced near party (≈2 × H100 or ≈8 × 4090 per party).
  4. ≥ 10–25 Gbit/s between API and near cells.

  Together these give ≈3.5 tok/s at 5 ms and ≈6–10 at 1 ms [E]. A laptop client gains from the network on 72B
  only below ≈13 ms RTT.
- **Large MoE with private experts**: the bytes floor (≈0.7 GB per width unit) caps it near 1 tok/s on 10 Gbit/s
  links. Meeting the target needs ≥ 100 Gbit/s to co-located near cells, **or** one of two changes:
  - a hybrid in which the trusted client computes the routed experts itself (it must hold all of them);
  - a product decision to reveal the routing to the near worker.
- **Do not pursue R4 for latency.** Published worker-side MPC is 27 s–5 min per token at 7B.

Not measured here: any real multi-host WAN, GPU near workers, and the int8 tensor-core kernel. Every number for
those is an estimate.

## Appendix: calculator used [E]

The parameters are in §3a. In brief:
- Rounds per pass: 61, 56, 160, 156.
- Worker weights per token per party: 0.23 B, 5.70 B, 58.1 B, and 728 B (GLM-5.3, private experts).
- API attention weights: 7B 0.82 B, 72B 12.1 B, GLM-5.3 ≈9 B (bf16, at 250 GB/s).
- o = 0.6 ms per round.
- Draft time: 3 ms per drafted token.
- Exact kernels: 120 / 645 / 13 000 G weight·tokens/s per device, the same constants as `scripts/estimate-speed.py`.
- MoE union of experts across w tokens: `E·(1 − (1 − k/E)^w)`.
- Bytes per width unit: `L·(d+I)·61/8` up, `L·(2I+d)·41.4/8` down on the critical path, and `2·L·(2I+d)·8` down
  for the seed replies.

Sources for [P]:
- [PUMA, arXiv 2307.12533](https://arxiv.org/abs/2307.12533)
- [Sigma, PoPETs 2024 / eprint 2023/1269](https://eprint.iacr.org/2023/1269)
- [BOLT, eprint 2023/1893](https://eprint.iacr.org/2023/1893)
- [FASTLMPI comparison table, arXiv 2412.16537](https://arxiv.org/pdf/2412.16537)
- [Survey table with CipherGPT and PUMA figures](https://sands.edpsciences.org/articles/sands/full_html/2025/01/sands20250020/sands20250020.html)
- BumbleBee: NDSS 2025 (cited only through the BOLT comparison)
