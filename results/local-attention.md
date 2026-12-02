# Attention on the hosted API: 2 rounds per layer for unfused / MoE models

Date: 2026-11-25. Local only, no cloud.

The hosted API is the trust boundary (it sees the prompt), so it runs the attention projections
(QKV and O, plaintext, public weights) itself. Workers compute only the MLP / experts on Shamir
shares, with Freivalds on every round and signed receipts. An unfused kernel then costs 2 rounds per
layer (GU, down) instead of 4 (QKV, O, GU, down), with no product matrices. The workers' privacy
model is unchanged: they still see only one share slot of normalised hidden states / MLP
activations.

- Code:
  - `crates/latent0-engine/src/full.rs` (`LocalAttention`, `Session::set_local_attention`)
  - `daemon.rs` (`LATENT0_LOCAL_ATTENTION`: auto when the checkpoint is cached and fits in RAM, `1` fetch, `0` off;
    never with fused kernels)
  - `latent0::model::load_attention_projections`
- Test: `crates/latent0-engine/tests/moe.rs::local_attention_halves_moe_rounds_with_identical_greedy_output`
  - Model: IBM Granite-3.1 1B-A400M, 32 experts, top-8, 24 layers.
  - Exactly 2 × 24 rounds per forward pass.
  - Greedy tokens identical to the plaintext model; 0 Freivalds failures.

## End to end (hosted stack, 3 real workers, netem ~0.25 s/round)

Model: Qwen2.5-0.5B-Instruct, unfused kernel, 24 tokens. Raw reports: `results/local_attention_runs/`.

| Attention | Draft | Rounds | Rounds/token | Wall | Decode |
|---|---|---|---|---|---|
| workers | off | 2,304 | 96 | 488.9 s | 19.9 s/tok |
| **API** | off | 1,152 | **48** | **255.2 s** | 10.1 s/tok |
| **API** | auto (self-draft, k=16) | 144 | 6 | **42.8 s** | 1.31 s/tok |

All three outputs are byte-identical, and 0 receipts were rejected. The local projections are 0.18 GB and
load in 0.3 s.

For GLM-5.3 (78 layers, MLA) the API-side projections are about 9B parameters (≈36 GB f32). This needs a big-RAM
or GPU API host. The daemon checks RAM and falls back to workers.
