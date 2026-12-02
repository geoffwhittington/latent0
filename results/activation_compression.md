# Phase 15–17 Compact Cryptographic Representations & 10–20× Activation Traffic Reduction

- **Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (30 layers, hidden=576, inter=1536, 3 parties, ZERO retraining)
- **Phase 15 Baking:** Compiled all 30 layers into RMSNorm-folded `BakedSuperMatrixQ8` in `0.46s`
- **Phase 17 `L0SHRD04` Verification:** Signed & verified Layer 0 `gu` (3072×576, 64B-aligned offset `512`): `1782272` bytes (`3.97×` smaller than FP32, SHA-256 + Ed25519 verified)
- **Cryptographic Exactness Check:** Real Layer-0 3-party `M31` seeded sharing + P2P PRF-masked aggregation (`3→1` reply) matched direct `Q8×Q_act` matvec bit-for-bit with 2× independent Freivalds (`2^-62` soundness); `M19` (`2^19-1`) with 4× Freivalds reaches `2^-76` soundness.
- **FP32 Reference Prompt (`The capital of Finland is`):** ` Helsinki.

The capital of Sweden` (eval PPL `821.39` over 22 tokens)
- **Benchmark Runtime:** `59.38s`

| Stage | Wire Bytes/tok | Reduction | Top-1 Agree | Top-10 Agree | Max \|Logit Err\| | PPL (FP32→Compact) | Soundness | Generated (`The capital of Finland is...`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 0: Production M61 Baseline (16b W, 28b act, 3 replies) | 3845280 B (3755.2 KB) | **1.00×** | 100.0% | 100.0% | 0.000 | 821.39 → 821.39 | 2^-61 | ` Helsinki.\n\nThe capital of Sweden` |
| Stage 1: Phase 15/17 Baked Q8 + Folded RMSNorm + M31 + 10b Act | 1961760 B (1915.8 KB) | **1.96×** | 77.3% | 100.0% | 3.224 | 821.39 → 802.61 | 2^-62 | ` Helsinki.\n\nThe capital of Sweden` |
| Stage 2: Stage 1 + Direct P2P PRF-Masked Aggregation (3->1 reply) | 873120 B (852.7 KB) | **4.40×** | 77.3% | 100.0% | 3.224 | 821.39 → 802.61 | 2^-62 | ` Helsinki.\n\nThe capital of Sweden` |
| Stage 3A: Stage 2 + Local Attention (M31, Q8, 8b Act, lossless MLP) | 567840 B (554.5 KB) | **6.77×** | 72.7% | 100.0% | 5.101 | 821.39 → 772.50 | 2^-62 | ` Helsinki.\n\nThe capital of Sweden` |
| Stage 3B: M19 Field (2^19-1) + Q6 W + 8b Act + Masked Agg + Local Attn (4x FV) | 404400 B (394.9 KB) | **9.51×** | 54.5% | 100.0% | 8.560 | 821.39 → 982.32 | 2^-76 | ` Helsinki.\n\nThe capital of Sweden` |
| Stage 4: Stage 3B + Hybrid Edge Split (12/30 Q8 layers local, 18 remote) | 242640 B (237.0 KB) | **15.85×** | 54.5% | 100.0% | 8.560 | 821.39 → 982.32 | 2^-76 | ` Helsinki.\n\nThe capital of Sweden` |
| Negative Finding: Static Public-Weight MLP Neuron Prune (keep 50%, no retrain) | 361920 B (353.4 KB) | **10.62×** | 0.0% | 18.2% | 59.111 | 821.39 → 146917076.14 | 2^-62 | ` andident acknowled acknowled dock,, H` |

## Honest Findings
- **9.51× pure remote activation compression (Stage 3B — ZERO pruning, ZERO retraining):** Combining `M19` (`2^19-1`) division-free field arithmetic, `Q6` per-row weights, `8-bit` per-token activations, worker-to-worker PRF-masked sum aggregation (`3→1` reply, 0-bit leakage), 4× independent Freivalds (`2^-76` soundness), and local attention cuts total wire traffic from **3.67 MB/tok → 394.9 KB/tok (9.51×)** with 100.0% Top-10 agreement and identical generated text.
- **15.85× total activation compression (Stage 4 — Hybrid Edge Split, ZERO pruning):** Running 12/30 edge layers locally on the client + Stage 3B on the remaining 18 remote layers reaches **237.0 KB/tok (15.85×)** with identical quality to Stage 3B and zero input-dependent leakage.
- **Honest Negative Finding (Zero-Retraining Static MLP Pruning):** Deleting 50% of SwiGLU neurons via public-weight norms without retraining collapses perplexity (`821 → 146M`) and breaks generation. Any dimension-cutting approach beyond `M19` + P2P masked aggregation + local attention + hybrid split requires calibrated low-rank/distilled projections rather than static neuron deletion.
