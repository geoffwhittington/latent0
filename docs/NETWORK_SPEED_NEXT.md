# Network speed: next levers (private inference, client on the user's device)

Date: 2026-11-25. Speed ≈ accepted tokens per pass / (rounds per pass × RTT(user, nearest worker)); rounds per
pass are fixed by the model (2 per layer: attention and SiLU are nonlinear and run on the client).
Measured (SmolLM2, local simulation): 0 ms → 8 tok/s, 5 ms → 5.6, 30 ms → 1.5 (`results/latency_runs/`).

## 1. Tokens per pass

**Done:** wide passes for high-acceptance drafts (`spec::MAX_DRAFT_K` = 48 for the self-draft; the session
width is chosen by `adaptive_k_optimal` from measured per-row and per-round costs).

**Tree speculation (implemented, opt-in `LATENT0_TREE_SPEC=1`).** v1 = the draft's greedy chain plus
second-best siblings at the first 3 depths (no extra draft compute). Exact (test
`speculative::tree_speculation_is_exact_and_accepts_more`). Measured with a different-model draft (SmolLM2-360M
for 135M), 4 prompts × 48 tokens: 3.15 → 3.43 tokens per pass (61 → 56 passes) for +3 rows per pass — worth it
where rows are cheap (dedicated/GPU workers), neutral on a CPU-contended laptop. Next: beam expansion (more
branches, batched draft levels) and turning it on automatically when the cost model says rows are cheap. Workers only apply
linear maps to rows, and attention, positions (RoPE) and the KV cache are on the client, so a token tree needs no
worker change:
- draft: expand the most probable paths level by level (batched draft steps, `Q8Mat::matmat`), N nodes;
- verify: one pass with the N nodes as rows; the client's `attend` takes per-row positions (`start + depth`) and
  an ancestor mask instead of the causal one;
- accept: walk the tree with the target's argmax from the root; keep the accepted path's KV rows (their
  positions are already the final ones), drop the rest; the next pass starts from the accepted leaf.
Gain: for a paired draft (α ≈ 0.6–0.8) accepted tokens per pass rise from ~2.5–4 (chain) to ~3.5–5.5 at the same
width. Larger for weak drafts; little for the self-draft (already ~10–20 per pass).

## 2. RTT

**Done:** per-user latency memory (anchor = the worker nearest to *this* user), direct links with relay fallback.

**Regional relay ownership (planned).** Behind NAT the relay is the path; today a worker's relay instance is
`HRW(all coordinators, worker id)`, possibly on another continent from both ends. Put the region in the relay URL
(`/v1/workers/{id}/session?region=R`, used by worker and client alike, so every instance computes the same owner),
and label peers with regions; the owner becomes `HRW(peers in R, id)`, falling back to all peers. Needs
coordinators deployed in several regions.

**NAT traversal (planned).** Coordinator as rendezvous (observed public address exchange, STUN-like), UDP hole
punching, QUIC transport with the same Noise NK inside; relay as fallback (symmetric NAT).

**Signed tickets for direct links (planned, required before public direct addresses).** The relay gates sessions
with API-minted tickets; a direct listener should require an API-signed (Ed25519) ticket that workers verify with a
published key, so a public direct address cannot be used for free compute.

## 3. Per-round overhead (once RTT is small)

At ~0 ms the round costs ~1.6 ms on dedicated machines (`docs/PROTOCOL_FLOW.md`), dominated by the exact kernel
on the critical-path worker. GPU workers and an exact int8 tensor-core kernel are the levers there.

## 4. Research: in-network nonlinearities

A co-located group of n = 5 independent operators (any 2 colluding learn nothing) evaluating attention and SiLU
by MPC would pay the user's RTT once per pass instead of twice per layer; whether its per-round MPC cost beats the
user RTT is the open question.
