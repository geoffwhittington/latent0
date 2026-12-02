# Phase 13 — Adaptive Multi-Model Inference & Laya Network Intelligence (`docs/PHASE13_ADAPTIVE_INFERENCE.md`)

> **Scope:** §§31–33: Exact speculative verification vs approximate confidence escalation, KV-cache & tokenizer compatibility honesty, Laya-guided pre-request routing inside the trusted API boundary, and pre-authorized speculative generation windows.
> **Raw Evidence:** [`results/phase13_runs/phase13_hw_adaptive_netsim.json`](../results/phase13_runs/phase13_hw_adaptive_netsim.json)
> **Source Code:** [`crates/latent0-universal/src/phase13_hw_adaptive_sim.rs`](../crates/latent0-universal/src/phase13_hw_adaptive_sim.rs)

---

## 1. Exact Speculative Verification vs Approximate Escalation Matrix

We strictly separate **distribution-preserving exact speculative decoding** from **approximate adaptive routing/escalation**, and explicitly account for KV-cache reconstruction and tokenizer boundaries:

| Strategy | Preserves Exact Target Dist.? | Tokenizer Match? | KV Cache Reusable? | Window `K` | Acceptance / Accuracy | WAN Handoffs / tok | Net `30 ms` WAN Speedup | Honest Switching Cost Accounting |
|---|---|---|---|---:|---:|---:|---:|---|
| **Exact Speculative (`SmolLM2-135M → 360M`)** | **YES (exact)** | Yes (`49,152`) | **No** (separate caches + rollback) | `4` | `74%` (`2.99` tok/win) | **`0.33`** | **`2.55×`** | Zero tokenizer re-encoding; batched `K=4` verification amortizes WAN RTT; rejected tokens rolled back cleanly |
| **Exact Speculative (`Qwen2.5-0.5B → 7B`)** | **YES (exact)** | Yes (`151,936`) | **No** (separate caches + rollback) | `4` | `78%` (`3.23` tok/win) | **`0.31`** | **`2.85×`** | Matches Phase 3 Track N7 (`3.06×` WAN gain); strict one-time preprocessing cursor prevents replay on rollback |
| **Laya Pre-Request Routing (`1.5B` vs `7B`)** | No (approx routing) | N/A (runs pre-LLM) | N/A (zero mid-stream switch) | `1` | `87.5%–91.7%` | `1.00` | **`2.40×` fleet cost** | Runs ONCE before LLM prefill inside trusted API / protected Laya island; **0 mid-stream KV reconstruction!** |
| **Mid-Stream Escalation (`1.5B → 7B`)** | No (approx) | Yes (`151,936`) | **NO (must full-prefill 7B!)** | `16` | `80%` | `1.00` | `1.65×` | **Honest penalty:** Switching mid-stream forces a full 7B KV prefill; profitable ONLY if escalation rate `< 25%` and output `> 32` tok |

---

## 2. Laya System One as the Privacy-Preserving Network Intelligence Layer (§32)

- **Strict Trust Boundary:** Prompt-aware routing (`simple` vs `complex`, `tool/modality` dispatch, `verify_draft?`) executes **exclusively inside the trusted API boundary OR inside a protected Laya Execution Island (`PkSealedMpc2P` / `0-round CKKS`)**.
- **Zero Leakage to Coordinator:** The coordinator receives ONLY the resulting **deterministic scheduling requirements** (`model_id`, `security_mode`, `window_tokens`, `max_intra_rtt_ms`). It NEVER sees the prompt or Laya's intermediate probabilities.
- **Deterministic Enforcement:** Pool authorization, privacy tier selection (`NativeLocal` vs `PkSealedMpc2P`), and credit billing remain 100% deterministic rules — never delegated to probabilistic model outputs.
