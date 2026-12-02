# Latent0 Weight-Aware Native Model Compiler (`experiments/model-compiler`)

Isolated experimental research workspace investigating weight-aware model representations, orthogonal basis transforms, Hessian-calibrated low-bit bitplanes, cross-tensor LUT fusion, MoE shared-LUT dispatch, and self-contained `.latent` v2 executable compilation on commodity CPUs.

## Quick Start (100% Local, Offline-Ready)

```bash
cd experiments/model-compiler
export PATH="$HOME/.cargo/bin:$PATH"

# 1. Run all 12 correctness, exactness, orthogonality, SVD-LLM, and .latent v2 integrity tests
cargo test --release --offline

# 2. Build all binaries (latent-compile, latent-run, phase2, latent-bench)
cargo build --release --offline --bins

# 3. Compile & bundle a standalone self-contained Phase 2 executable (Tied-Head QuaRot + GPTQ + AVX2 Bitplanes)
./target/release/latent-compile compile \
  --profile p2_quarot_b4 \
  --output artifacts/smollm2-p2-quarot-b4.latent \
  --bundle-exe artifacts/compiled-smollm2-p2 \
  --runtime-bin target/release/latent-run

# Or the compact 70.35 MiB total standalone binary (Convex Staircase: 111x 4-bit + 99x 3-bit BalancedOdd, 203+ tok/s):
./target/release/latent-compile compile \
  --profile p2_staircase_compact \
  --output artifacts/smollm2-p2-staircase.latent \
  --bundle-exe artifacts/compiled-smollm2-p2-compact \
  --runtime-bin target/release/latent-run

# 4. Run the standalone executable directly (defaults to physical core count = 4T)
./artifacts/compiled-smollm2-p2 --prompt "Explain how photosynthesis works in two clear sentences:" --max-tokens 48
./artifacts/compiled-smollm2-p2 inspect

# 5. Start the local-only (127.0.0.1) OpenAI HTTP + real SSE streaming server
./artifacts/compiled-smollm2-p2 serve --host 127.0.0.1 --port 18089
# Test SSE streaming:
curl -N -X POST http://127.0.0.1:18089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Count from one to five."}],"max_tokens":32,"stream":true}'
```

## Reproducing Phase 2 Experiments

```bash
./target/release/phase2 audit              # §17 Baseline quality audit (10 schemes)
./target/release/phase2 track-d-mt         # Tracks D & E: 1T/2T/4T/8T thread scaling + LUT fusion
./target/release/phase2 track-b-a          # Tracks B & A: QuaRot, 12-domain GPTQ, BalancedOdd, SpQR
./target/release/phase2 track-c-mixed      # Track C: Tied-Head QuaRot, V-GPTQ, SVD-LLM, 210-tensor Fisher-KL
./target/release/phase2 track-c-staircase  # Track C: Convex Staircase Mixed-Precision Pareto frontier
./target/release/phase2 track-g-unconv     # Track G: Kronecker, L1i tiny op, Granite-3.1-1B-MoE 8-expert LUT
./target/release/phase2 track-scale        # §16 Scaling: SmolLM2-360M & Qwen2.5-1.5B (DRAM regime)
python3 scripts/generate_phase2_artifacts.py  # Regenerate pareto-frontier.json, CSVs, and all 9 SVG charts
```

## Key Documentation & Artifacts

- `OVERNIGHT-REPORT.md` — Complete Phase 2 executive report, master tables, and answers to all 15 §27 questions
- `RESULTS.md` — Detailed Phase 1 + Phase 2 empirical measurements across all matrices, models, and tracks
- `DESIGN.md` — Compiler architecture, `.latent` v2 format, Tied-Head QuaRot, BalancedOdd AVX2 LUT kernels, and Convex Staircase allocator
- `RESEARCH.md` — Literature survey (Ditto, da4ml, T-MAC, AQLM, QuaRot, GPTQ, SpQR, SVD-LLM, QuIP#) and novelty boundaries
- `PROGRESS.md`, `research-journal.md`, `hypotheses.md`, `failed-experiments.md` — Persistent autonomous research logs
- `pareto-frontier.json`, `experiment-log.jsonl`, `best-candidates/`, `results/p2_master_summary.csv`, `results/charts/p2_01..p2_09_*.svg`
- `NEXT-STEPS.md` — Concrete roadmap to integrate into Latent0 production and scale to 7B+/ARM/AVX-512
