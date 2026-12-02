# Network and performance roadmap (S1 / S2 / S3 / R3 / R4)

Status: **evaluation**. Every number carries a label:
**[M]** measured (file cited), **[E]** estimate derived arithmetically from measured numbers (derivation shown),
**[H]** hypothesis (no measurement here supports the size; needs an experiment).
All [M] numbers come from one 4-core laptop with simulated WAN (`tools/netem-proxy`); none is a real
multi-host WAN measurement. Not an encryption system; privacy statements assume the threshold model.

## 0. The cost model everything below plugs into

| Quantity | Value | Label / source |
|---|---|---|
| Rounds per pass | 2L+2 fused (62 for 135M; 51 = 2·24+2+1 for Qwen2.5-0.5B), 4L+2 unfused (114 for 7B) | [M] receipts, `results/distributed-performance-optimization.md`, `results/model-scaling-analysis.md` |
| Cost per round | ≈ RTT + 5–13 ms (135M) | [M] same file, §1 |
| 135M decode s/token at RTT 0/5/20/50/100 ms | 0.325 / 0.635 / 1.632 / 3.906 / 6.858 | [M] same file, §1 |
| 1.5B decode at 50 ms, no draft / draft k=3 | 6.75 / 2.93 s/token (2.30×) | [M] same file |
| 7B unfused decode LAN / 50 ms / 50 ms + draft | 2.68 / 8.63 / 6.77 s/token | [M] same file |
| Exact kernel, 1-row vs 4-row pass (135M, 1 thread) | 97.9 ms vs 213.9 ms (per-row cost 0.55×) | [M] same file |
| Quorum idle time at 50 ms RTT | > 90% | [M] `results/elastic-worker-scaling.md` |
| Relay vs local decode on LAN | 0.25 vs ≈0.21 s/token → ≈0.65 ms per round of relay overhead | [E] from [M] `results/api-speed-optimizations.md` (0.04 s ÷ 62 rounds) |

Per token ≈ passes × rounds × (RTT_eff + work). The levers are: fewer passes per token, fewer rounds per pass,
lower RTT_eff (placement, direct links, tails), less work per round, and more sessions per worker.

## 1. What is already done (do not re-propose)

| Item | State in code | Evidence |
|---|---|---|
| Compact t+1 replies | `ss.rs`: an **active set** of t+1 parties answers with λ-weighted low-k/high-c bits; the other n−t−1 compute and **hold** as hot spares; the spare role rotates every round | [M] −43% client bytes, `results/bandwidth.md` |
| Hedging | `LATENT0_SS_HEDGE_MS` (default 250): once the first active reply arrives the client waits ≤ max(4 × first, 250 ms); a miss → `FETCH` to every live party (**one extra RTT**), full replies, first t+1 used; `LATENT0_LEASE_MS` (30 s) replaces a worker | code: `ss.rs` compact path |
| Racing among n | only on the full-reply path (first t+1 of n) | code |
| Client speculative decoding (exact, fixed width k+1) | `ckks/src/spec.rs`, default k=3 | [M] 2.22× (360M @50 ms, median of 3), 2.30× (1.5B), 1.28× (7B, compute-bound) |
| RTT-adaptive prefill (plain vs fused) | `serve-client` EWMA of round cost | [M] 172-token prompt at 100 ms: 28.1 → 24.0 s |
| Client LM head (tied models) | `Session::local_lm_head` | [M] −1 round per pass |
| Prefix KV cache (client-side) | `e36943a` | [M] short chat prefill 4.6 → 1.7 s |
| Concurrent sessions per worker | S2 | [M] 2.48× aggregate at 4 sessions/worker, 50 ms |
| GPU weights resident in VRAM | `latent0-gpu`: weights uploaded once per `QMatrix` (`m.accel` slot); only share limbs move per call | [M] kernel 1.5–3.3× vs 8-thread CPU per device; [M] e2e 3.9× *slower* with 3 parties on one iGPU (`results/gpu-backend-analysis.md`) |
| Latency-ranked placement | `scheduler.rs::rank` uses smoothed `reply_ms` per worker (not per client region) | code |

## 2. Main candidates

| # | Idea | Expected gain | Cost | Privacy / verification impact | Prerequisite |
|---|---|---|---|---|---|
| N1 | **Geo-aware quorum placement** (rank by client↔worker RTT per client region, not just worker reply time) | [E] 135M decode 3.906 → 1.632 s/token if RTT 50 → 20 ms (**2.4×**, from the [M] RTT table); ≈ rounds × ΔRTT generally | scheduler only: RTT probes per region, `Cand.reply_ms` → per-(region, worker) | **trade-off**: concentrating a quorum in one region raises correlated-operator/jurisdiction risk. Keep I1 and add a min-distinct-jurisdiction rule for high tiers. Verification unchanged | RTT telemetry (P10) |
| N2 | **Direct client↔worker links** (QUIC; WebRTC for browsers), coordinator for signalling + relay fallback | [E] saves (RTT_via_coord − RTT_direct) per round: 0 when the coordinator is on-path, up to ~2× RTT_eff when client and workers are near each other but far from it; plus ≈0.65 ms/round relay overhead | NAT traversal, TURN fallback, connection migration; Noise NK stays inside | **improves** metadata privacy (the coordinator no longer sees per-round sizes/timing); E2E Noise unchanged; receipts unchanged | PLAN open question E; P1 transport |
| N3 | **Adaptive hedge + 3-of-4 racing** | [E] removes the escalation penalty (≥ 250 ms + 1 RTT) on rounds where an active party straggles; frequency on real WAN unknown [H] | racing = full 61-bit replies from all n=4: 4×61 = 244 vs 3×52 = 156 bits per output element (**+56% download**) [E from `results/bandwidth.md`]; cheaper variant: per-worker p95-based hedge deadline instead of the 4×/250 ms rule | none: replies are functions of one share; Freivalds on the reconstruction as today | per-worker latency histograms |
| N4 | **Cross-request batching** (merge concurrent sessions' rounds into one kernel call per op) | [E] compute-bound (LAN/7B): up to 1/0.55 = **1.8×** per-row from the [M] 4-row kernel; network-bound (50 ms): ≈ nothing beyond today's concurrent sessions (2.48× [M]) | lock-step round alignment (adds ≤ 1 round of wait per session); batched kernel path for 2–8 rows (S3) | I1 is per job, so allowed; **weakens S2 isolation** (sessions currently run in separate party hosts) — batch only sessions of the same tier, inside one isolated host; batch size is metadata | S3 batched kernel |
| N5 | **RTT-adaptive speculation (k from measured round vs pass cost) + prefix KV reuse** | [M] fixed k=3: 2.2–2.3× at 50 ms for 360M/1.5B; [H] adaptive k recovers part of the 7B gap (1.28× [M]) by using k=1–2 when passes are compute-bound | client logic only | pass width must stay fixed **within a session** (the spec.rs rule), so choose k per session from the RTT measured at setup, not per pass | none |
| N6 | **GPU on separate machines** | [M] 1.5–3.3× kernel per device; [E] end-to-end gain only on compute-bound work (prefill, 7B decode); ≈ 0 for network-bound decode | per-party GPU host; measurement on ≥ 2 machines | none (GPU sees what the worker CPU sees; bit-exact; Freivalds catches faults); residual: VRAM not zeroised between jobs (`results/security-invariants.md`) | real multi-host test |
| N7 | **Pre-verified warm pools** (workers kept loaded; client Freivalds sets precomputed; a canary job run before admission) | [M] cold costs it removes: 0.5B cold worker load 76 s, 1.5B client warm-up 197.5 s, 7B Freivalds-set wait 436–473 s (since fixed), warm host load 0.03 s | idle RAM on workers; canary compute | none; canaries are synthetic. Freivalds sets stay secret and single-use | S5 elastic scheduling |
| N8 | **Coordinator-gated piece chaining** (piece i's workers hand outputs to piece i+1's workers) | [E] **0 in the client-aided tier**: every piece boundary is also a client non-linear step, so no client round is saved (`docs/SHARDING.md` §1). Only useful under R4 | — | see §4 | R4 |

### 2.1 Entropy-gated cascading — **research hypothesis, not a speed-up option**

"Let a small model answer when it is confident, and call the large verified model only otherwise" is **not
equivalent to running the large model**: small-model confidence does not reliably predict agreement with the large
model, and the output would no longer be the verified target's choice. Status: [H]. It may only be studied as a
separate, explicitly labelled product mode, gated on quality benchmarks (reasoning and code suites, disagreement
rate vs the target at matched prompts) and never reported as "verified inference by model X".
**Exact speculative decoding (every emitted token = the verified target's argmax) stays the default.**

## 3. Wild set

| # | Idea | Expected gain | Cost | Privacy / verification | Prerequisite |
|---|---|---|---|---|---|
| W1 | **Ternary secret-shared kernels** (BitNet-b1.58-class weights ∈ {−1,0,1}): `y = Σ ±x_j` over shares, no multiplies | [H] 2–4× worker compute; [E] weight bytes 2 → ~0.25 B/weight (8×), i.e. download/RAM 8× smaller | needs natively ternary-trained models (a different model, own manifest and quality numbers); new kernel | Freivalds unchanged (rᵀW over the ternary integers); exactness trivially easier | R1 IR (new weight format) |
| W2 | **FSS whole-block MPC** (client = trusted dealer of FSS keys/Beaver triples; workers evaluate non-linear steps among themselves) | [E] client RTTs per pass 2L+2 → ~1 (input + output); worker↔worker rounds replace them | [H] key material per token is likely **10–100× today's client bytes** (one DCF/LUT key of ~0.5 KB per comparison-like op × thousands of activations per layer) — moves cost from RTT to upload/precompute | needs R4's integrity story (MAC'd shares / replicated checks); Freivalds only for the linear parts; honest-majority or dealer assumption | R4.1 design |
| W3 | **Jacobi / lookahead decoding** (draft-free parallel fixed-point guesses) | [H] 1.2–1.5× at 50 ms; [M] the model-free prompt-lookup variant gave only 1.19 tokens/pass (negative result) | wider passes (4-row = 2.18× a 1-row pass [M]) | exact (accepts only target-argmax tokens); fixed width per session | none |
| W4 | **Activation wire compression (12–16 bit with error feedback)** | [H]; [M] evidence is negative without error feedback: 24-bit activations raised max logit error to 1.1e-2 and 20-bit to 0.12 (`results/bandwidth.md`) | — | **shares are uniform field elements and do not compress**; only the plaintext precision (`LATENT0_SS_ACT_BITS`) or the field size (R3.1, [E] 25–35%) can shrink them. Any encoding must be **fixed-length**: sparse/variable-length coding of x would leak sparsity even though share values do not | R3.1 smaller field first |
| W5 | **Warm pools + 3-of-4 racing as the default high tier** | combination of N3 + N7 | +56% download [E] | none | N3, N7 |

## 4. Security analysis: coordinator-gated piece chaining (N8, for R4)

Rule to preserve: **I1 — no identity or operator holds more than one share slot of a job** (`latent0-verify`
exposure ledger; `scheduler.rs` binds an operator to one party).

| Requirement | Mechanism |
|---|---|
| Piece i, party j may only hand data to piece i+1, **party j** (same slot) | the client signs a per-job routing table `(piece, slot) → worker identity key`; the receiver checks the sender's slot = its own slot; the exposure ledger records both cells under slot j |
| The coordinator must not see shares | worker↔worker Noise links with keys pinned from the signed registry; coordinator forwards ciphertext only (or brokers a direct link) |
| A worker must never receive two slots, including via replacement | replacement worker for (i+1, j) is admitted only after a ledger check against **all** pieces of the job (not just piece i+1) |
| Collusion of (i, j) and (i+1, j) gains nothing | they hold the same slot: still one share of each value; no new threshold exposure |
| Re-randomisation across trust domains | if piece i, j and i+1, j are different operators, re-share with fresh randomness (zero-sharing from the client seed) at the hand-off so long-lived share streams are not linkable across operators beyond what one slot already reveals |
| Integrity | the hand-off value is a Freivalds-checked output only if the client still sees it; with chaining it does not → needs R4's MAC/replicated checks per hop. **Without those, chaining weakens verification and is not allowed** |

## 5. Recommended order

| Order | Item | Why first |
|---:|---|---|
| 1 | N5 adaptive k + prefix reuse | client-only, measured base gain, no protocol change |
| 2 | N1 geo-aware placement | scheduler-only; [E] 2.4× at 50→20 ms is the largest single lever |
| 3 | N7 warm pools | removes [M] minute-scale cold costs from TTFT |
| 4 | N3 adaptive hedge (p95 deadlines); racing only for a premium tier | tail latency on real WAN; needs real-WAN data first |
| 5 | N4 cross-request batching (cloud tier) | compute-bound throughput; needs the S3 batched kernel |
| 6 | N2 direct QUIC links | large but engineering-heavy (NAT); improves metadata privacy |
| 7 | N6 GPU multi-host measurement | evidence for S3 gate |
| 8 | R3.1 smaller field (instead of W4) | the only sound bandwidth lever for shares |
| 9 | W3 lookahead, W1 ternary (model-dependent), W2 FSS/R4 | research |
| — | Entropy-gated cascading | research hypothesis only (§2.1); never default |
