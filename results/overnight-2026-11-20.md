# Overnight 2026-11-20: single binary, SDK, credits, coordinator scaling, decoding experiments

Everything below ran on the local test bench: one host, i7-7820HQ with 4 cores and 8 threads,
30 GB RAM, small models. No cloud resources were used. Loopback and simulated-WAN results are
reported separately. Any number not marked as measured is an estimate.

## 1. What was built

| item | where | state |
|---|---|---|
| One `latent0` executable: CLI, private client, contributor party host, research and engine commands, all in-process | `apps/cli` (bin), `crates/latent0-engine` (was `ckks/`), `crates/latent0-research` (`cli.rs`) | implemented, e2e tested |
| SDK used by the CLI (and the future desktop app): `Api`, `PrivateClient`, `Contributor`, `run_prompt` | `crates/latent0-sdk` | implemented, unit tests |
| Scoped tokens (inference / contribute / both) | `POST /v1/tokens`, `latent0 token create` | implemented |
| Credits: ledger, reservations, worker-attested two-phase settlement, earnings only from verified replies | `services/api/src/credits.rs`, migrations 0014–0015 | implemented, e2e tested, independently reviewed (fixes in) |
| `latent0 run --contribute [--max-wait]` (earn first, then run) | SDK `run_prompt` | e2e tested |
| Coordinator horizontal scaling: HRW ownership, epoch leases, draining, redirects | `services/coordinator`, `docs/COORDINATOR_SCALING.md` | implemented, reviewed; consensus gaps open (see §5) |
| Relay tickets: CLI processes never hold the coordinator master token | `crates/latent0-proto/src/ticket.rs` | implemented, tested |
| Design docs: plan DAG, MoE sharding, MB slicing (with zstd measurements), network performance roadmap | `docs/` | done (docs only) |
| Experimental cascade decoding (opt-in, lossy) + offline quality evaluator | `spec.rs`, `examples/cascade_eval.rs` | measured: **negative** |

CKKS (experiments 2 and 4) now needs `--features ckks` on nightly. The product builds on stable.
`latent0 do` (agentic tasks) is **not** implemented; the command says so.

## 2. Equivalence and regressions (measured)

**Single binary vs before**, `scripts/e2e-full-stack.sh` (SmolLM2-135M, 3 workers, verified):
- All 5 benchmark cases produce identical output hashes before and after
  (`results/overnight_runs/{baseline,single-binary}-135m.json`). All runs are verified, with 0
  rejected receipts.
- The first single-binary run was slower on 32-token decode (8.17 s vs 6.24 s). The cause was
  the client's adaptive choices (plain vs fused prefill, local vs remote LM head), which flip
  near their thresholds. It was not the in-process host.

**Controlled A/B**, same script, fixed `LATENT0_CLIENT_LM_HEAD=1` and
`LATENT0_PREFILL_PLAIN_MIN=0`. Three 64-token cases × 2 reps, old and new runs alternating
(`results/overnight_runs/ab/`):

| build | 64-token decode, 6 runs (s) | mean | outputs | rejected |
|---|---|---|---|---|
| old (`latent0-worker` service + `ss-party` child) | 14.06 14.87 14.68 13.32 15.72 14.20 | 14.48 | identical | 0 |
| new (in-process party host) | 15.51 14.16 13.56 14.57 13.61 13.75 | 14.19 | identical | 0 |

There is no measurable regression: about 2% difference, inside the noise. Old and new outputs are
byte-identical, and every run has 3904 rounds.

**Remote-worker tests** (real loopback WebSocket workers, now in-process hosts): 4 of 4 pass.
They cover verified full-model inference, a worker dying mid-session, pinned replacement, and a
spare requested at failure time or at start.

## 3. Credits e2e (measured; `scripts/e2e-credits.sh`, `results/overnight_runs/credits-e2e.json`)

**Setup:**
- 4 accounts on the local stack: 2 network-pool contributors, a payer (400 credits granted), and
  a requester with **0 credits**.
- The requester runs `latent0 run "Explain quantum computing in one sentence." --contribute
  --max-wait 10m`.
- CLI processes use only API-minted relay tickets.

**Final run** (worker-attested settlement):
- The requester's in-process contributor joined the pool and served the payer's 7 sessions.
  Each one was verified by the payer's client, and every worker attested its own replies, which
  matched the client's claims exactly (for example 2043 replies each).
- It earned 10 credits (+2 or +1 per session) and then ran its own prompt on 3 workers:
  32 tokens, 6129 receipts verified, 0 rejected.
- Total wall time was 137 s, mostly waiting for verified work.
- The prompt cost up to 9 credits; 9 were charged and the workers were paid 2 credits each.
  Final balances: requester 4, contributors 13 each, payer 350.

## 4. Decoding performance (measured)

**Cascade quality** (plaintext simulation of the exact acceptance rule; target SmolLM2-360M,
draft 135M, k=3; 24 prompts, 8 each code / reasoning / general; 48 tokens;
`results/cascade_runs/smollm2-360m-k3.json`):

| mode | outputs identical to target | agreement | tokens per target pass |
|---|---|---|---|
| exact speculative (default) | 100% | 100% | 3.00 |
| cascade m=0.9 | 95.8% | 96.2% | 3.01 |
| cascade m=0.7 | 75.0% | 84.4% | 3.10 |
| cascade m=0.5 | 50.0% | 69.5% | 3.19 |
| cascade m=0.3 | 25.0% | 49.2% | 3.29 |

**Conclusion: cascading is not worth it with a same-family draft.** Exact speculative decoding
already reaches 3 of a possible 4 tokens per pass. Cascade stays opt-in and experimental, kept
only for a weak-draft/huge-target test.

**Product-path speed** (`scripts/bench-product.sh`):
- Topology: 3 pool contributors (1 thread each), client, coordinator and API on one 4-core host.
- Model: SmolLM2-360M; draft SmolLM2-135M (k=3, exact).
- Protocol: Shamir 2-of-3 + Freivalds + receipts.
- Fixed knobs: client LM head, fused prefill.

| network | config | median s/token | target passes | output vs base | rejected |
|---|---|---|---|---|---|
| loopback | base | 0.407 | 360 / 364 tokens | — | 0 |
| loopback | spec | 0.415 (0.98×) | 108 / 364 tokens | 6/6 identical | 0 |
| 50 ms RTT (simulated, netem proxy) | base | 4.79 | 282 / 288 tokens | — | 0 |
| 50 ms RTT (simulated) | spec | **2.04 (2.34×)** | 84 / 288 tokens | 6/6 identical | 0 |

On loopback the 4-core box is compute-bound. Speculative decoding cuts target passes 3.3× but the
wider passes cost the same worker CPU, so there is no speedup. The gain shows up when rounds are
latency-bound (WAN rows). Raw data: `results/product_bench/`.

## 5. Independent reviews (security-relevant; flag to the user)

**Credits, SDK, in-process host and tickets.** One HIGH and six MEDIUM findings.

The HIGH: the client alone decided its bill, so a modified client could settle 0 tokens. It is
**fixed**. Workers attest signed-receipt counts per job, and settlement is two-phase: after a
grace period it charges max(client claim, attested floor), capped by the reservation.

Mediums fixed:
- settling after expiry no longer allows a double spend;
- a worker's key can no longer be copied into another account;
- the local OpenAI endpoint now needs a key and refuses browser `Origin` and non-loopback `Host`;
- the GPU kernel is refused next to unverified pools;
- part-file and temp-file name races are fixed;
- the userinfo URL bypass is closed;
- scoped tokens are preferred over the login token;
- the draft model is bound to the target it was checked with.

Medium recorded as an **accepted risk**: with `run --contribute`, the user's own prompt and tokens
share a process with code that parses untrusted party traffic. A separate-process mode for that
case is a follow-up. This trades against "no outside processes".

**Coordinator scaling.** No HIGH, and no path to plaintext. Fixed: id validation before redirect,
`--allow-non-loopback` enforcement, and the SDK following 307 redirects for POST.

**Open:** leases are not cluster-exclusive under a partial partition; views are adopted
unauthenticated (an epoch of u64::MAX locks the cluster); peers are never pruned; the key pin can
be lost when an owner crashes; registry writes block.

**Verdict:** fine for planned scaling among trusted instances, not for unattended autoscaling.

**Open-pool Sybil risk.** Each account is one operator, but accounts are cheap. Until stake,
probation tiers or network diversity are in place, treat the open network pool as a demo-grade
trust model (`docs/CREDITS_AND_SDK.md`).

## 6. Not done tonight (honest list)

- MB-scale sub-layer slicing: specified only (`docs/MB_SLICING.md`). The registry already cuts
  ≤16 MiB shards. zstd gives only 1.10–1.36× on W16 (measured), close to the entropy bound, so the
  win is in scheduling granularity, not compression.
- MoE expert sharding, the plan DAG for multimodal and diffusion models, direct QUIC, cross-request
  batching, FSS, ternary kernels: design docs only. Each new primitive needs explicit privacy and
  verification coverage before use (see the coverage table in `docs/PLAN_DAG.md`).
- `latent0 do`, device-code login, streaming `serve`, desktop app integration (the SDK is ready
  for it), web-page updates (another agent owns `services/web`).
- One coordinator cluster test (`owner_removed_by_new_view_epoch_hands_workers_over`) failed once
  while an e2e stack loaded the box, then passed 3/3 standalone and 3 full-suite runs. It has a
  fixed 6 s convergence budget with probes on the blocking pool. It was not loosened; see
  review finding 7.
- Nothing ran in the cloud, as instructed. Scripts (`deploy-bench-vm.sh`, the systemd unit) were
  updated for the single binary but not exercised.
