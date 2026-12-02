# Phase 8 — Virtual Models, Progressive Adaptive Inference, Heterogeneous Targets & Native C ABI

## 1. Executive Summary

Phase 8 completes the Universal Compiled AI Execution Platform across four layers:
1. **Virtual Models (`latent0-auto`, `latent0-fast`, `latent0-reasoning`, `latent0-decision`, `latent0-creative`, `latent0-private`)** backed by real compiled **Laya** (`convaiinnovations/laya`) running strictly inside the trusted API boundary (`0 B` prompts sent to coordinator) with deterministic security and cost guardrails.
2. **Progressive Compiled Model Families** (`Q4` base + `Q4` residual refinement sharing `L0ART003` artifact storage -> **`14.3×` lower reconstruction error** and **`28.3%` smaller storage** than separate Q4+Q8 artifacts).
3. **Adaptive Inference** explicitly separating **Exact Target-Distribution Speculative Decoding** (`exact_match = true`, `64.0%` acceptance on real `SmolLM2-135M -> 360M`) from **Approximate Confidence-Driven Escalation** (`20.8%` escalation rate, `1.06×` speedup, `45.8%` token agreement — explicitly marked approximate!).
4. **Universal Control-Plane DAG Scheduling**, **Heterogeneous Hardware Target Descriptors**, and a **Stable Native C ABI (`crates/latent0-ffi`, `liblatent0_ffi.so` / `.a` + `latent0.h`)** verified offline with standalone C and Python `ctypes` demos.

Raw measurements & artifacts:
- [`results/phase8_runs/phase8_adaptive.json`](../results/phase8_runs/phase8_adaptive.json)
- [`results/phase8_runs/hardware_targets_host.json`](../results/phase8_runs/hardware_targets_host.json)
- [`results/phase8_runs/smollm2_q4_base.l0art`](../results/phase8_runs/smollm2_q4_base.l0art) & [`smollm2_q4_residual.l0art`](../results/phase8_runs/smollm2_q4_residual.l0art)

---

## 2. Virtual Model Routing via Real Laya (`crates/latent0-universal/src/virtual_models.rs`)

| Requested Model | Prompt Summary | Policy | Laya Choice | Resolved Model | Resolved Security Mode | Policy Override | Coordinator Prompt Bytes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `latent0-auto` | *"What is the capital of France?"* | default | `fast` (`769 ms`) | `HuggingFaceTB/SmolLM2-135M-Instruct` | `NativeLocal` | None | **`0 B`** |
| `latent0-auto` | *"Prove infinitely many primes 3 mod 4 + lock-free B-tree in Rust"* | default | `reasoning` (`866 ms`) | `HuggingFaceTB/SmolLM2-360M-Instruct` | `NativeLocal` | None | **`0 B`** |
| `latent0-auto` | *"Generate an oil painting image of a red lighthouse"* | default | `creative_media` (`797 ms`) | `stabilityai/sd-turbo` | `NativeLocal` | None | **`0 B`** |
| `latent0-auto` | *"Classify whether this email is spam or billing support"* | default | `decision` (`758 ms`) | `convaiinnovations/laya` | `NativeLocal` | None | **`0 B`** |
| `latent0-private` | *"Generate an image of a lighthouse at sunset"* | default | `creative_media` (`770 ms`) | `HuggingFaceTB/SmolLM2-360M-Instruct` | **`PkSealedMpc2P`** | **Privacy guardrail overrode Laya** (non-2PC media blocked!) | **`0 B`** |
| `latent0-auto` | *"Prove Fermat's Little Theorem + write Rust code"* | `max_cost_tier = 1` | `reasoning` (`770 ms`) | `HuggingFaceTB/SmolLM2-135M-Instruct` | `NativeLocal` | **Cost guardrail clamped to tier-1** | **`0 B`** |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | *"Complex proof..."* | default | *Not invoked (`0.0 ms`)* | `HuggingFaceTB/SmolLM2-135M-Instruct` | `NativeLocal` | Never silently substitutes concrete models! | **`0 B`** |

---

## 3. Progressive Compiled Model Families (`L0ART003`)

Measured on real `HuggingFaceTB/SmolLM2-135M-Instruct` layer-0 `gate_proj [1536 × 576]`:

| Representation | Stored Bytes | Rel. Frobenius Error vs FP32 | Storage vs Separate `Q4 + Q8` |
| :--- | ---: | ---: | :--- |
| FP32 Reference | `3,538,944 B` | `0.00000` | — |
| `base` tier (`Q4G64Matrix`) | `497,664 B` | `0.11063` | Base tier only (`7.1×` smaller than FP32) |
| `base + residual_refinement` (`Q4 + Q4_resid`) | **`995,328 B`** | **`0.00772` (`14.3×` lower error!)** | **`-28.3%` smaller** than separate Q4+Q8 (`1,388,544 B`) |

---

## 4. Exact Speculative Decoding vs Approximate Confidence Escalation

Measured on real cached `SmolLM2-135M-Instruct` (draft) + `SmolLM2-360M-Instruct` (target), `24` generated tokens on prompt `"The capital of France is Paris, which is famous for"`:

| Decoding Mode | Distribution Guarantee | Wall Time | Throughput | Speedup vs Target | Acceptance / Escalation | Fidelity vs Target-Only |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Target-Only (`SmolLM2-360M`)** | Exact reference | `2,900.5 ms` | `8.27 tok/s` | `1.00×` | — | Reference |
| **Exact Speculative (`K = 4`)** | **Provably identical target distribution** | `3,644.7 ms` | `6.58 tok/s` | `0.80×` (local CPU) | `64.0%` accepted | **`100%` exact token-for-token match!** |
| **Approx Confidence Escalation** | **Approximate (NOT target distribution!)** | `2,739.9 ms` | `8.76 tok/s` | **`1.06×`** | `20.8%` escalated | `45.8%` exact token agreement (fluent divergence) |

**Honest engineering finding:** On 0 ms local CPU with a small `2.6×` target/draft gap (`360M / 135M`), exact speculative verification (`K=4`) pays `0.80×` overhead because 5-token verify is compute-bound locally; exact speculative decoding becomes a net wall-clock win when either the target/draft ratio is large (`135M -> 7B`, `50×`) OR WAN network RTTs dominate per-step latency (`Phase 4/5` 2PC). Confidence escalation saves compute immediately (`1.06×` even at `2.6×` gap) at the cost of approximate output divergence.

---

## 5. Heterogeneous Hardware Targets & Universal DAG Scheduler

- **Universal Control-Plane DAG Scheduler (`crates/latent0-universal/src/scheduler.rs`)**: Schedules multi-stage heterogeneous workloads (e.g., GPU diffusion stage + distinct-operator 2PC CPU Laya stage) enforcing `hardware_target`, `SecurityMode`, `operator_domain` separation, `free_ram_mb`, warm artifact cache affinity, and metro locality — with **`0 B` coordinator data plane**.
- **Heterogeneous Target Benchmark Harness (`scripts/bench-targets/run_target_bench.sh`)**:
  - Verified on this host: **`x86_64-linux-avx2`** (8 cores, AVX2 + AES-NI).
  - Unmeasured descriptors (`x86_64-linux-avx512`, `aarch64-linux-neon`, `apple-metal`, `nvidia-cuda`, `amd-rocm`) are explicitly recorded as `not_measured_on_this_host` (zero fabricated GPU/Apple Silicon numbers).

---

## 6. Stable Native C ABI (`crates/latent0-ffi/`) & Offline Demos

- Built `target/release/liblatent0_ffi.so` (`12 MB`) and `target/release/liblatent0_ffi.a` (`143 MB`) with C99 header [`crates/latent0-ffi/include/latent0.h`](../crates/latent0-ffi/include/latent0.h).
- **Standalone C Demo ([`examples/c_offline_demo/main.c`](../examples/c_offline_demo/main.c))**: Compiled with `gcc`, verified signed `results/phase6_media/bge_small_v3.l0art` offline, and computed real `BAAI/bge-small-en-v1.5` embeddings (`cos(query, Paris) = 0.8158` vs `cos(query, Bananas) = 0.3302`) with **zero hosted network**.
- **Standalone Python `ctypes` Demo ([`examples/c_offline_demo/demo.py`](../examples/c_offline_demo/demo.py))**: Verified signed `results/phase7_runs/laya_systemone_v3.l0art` offline and executed real `convaiinnovations/laya` System One (`billing.noul = 0.9416`, `urgency.score = 1.8990`) with **zero hosted network**.
