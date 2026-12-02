#!/usr/bin/env bash
# Reproducible end-to-end runner for all Latent0 Model Compiler experiments (§17).
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."

echo "=== 1. Build release binaries ==="
cargo build --release --offline

echo "=== 2. Run correctness, adversarial, overflow, and integrity tests ==="
cargo test --release --offline

echo "=== 3. Weight Structure Analyzer (§4) ==="
./target/release/latent-bench analyze --out results/weight_analysis.json

echo "=== 4. Reference Baselines (§3) ==="
./target/release/latent-bench bench-baselines --out results/baselines.json

echo "=== 5. Experiment A: Native Arithmetic Synthesis (§5) ==="
./target/release/latent-bench bench-exp-a --out results/exp_a.json

echo "=== 6. Experiment B: Dictionary Compilation (§6) ==="
./target/release/latent-bench bench-exp-b --out results/exp_b.json

echo "=== 7. Experiment C: Bitplane LUT Compiler (§7) ==="
./target/release/latent-bench bench-exp-c --out results/exp_c.json

echo "=== 8. Experiment D: Structural Factorization & MoE (§8) ==="
./target/release/latent-bench bench-exp-d --out results/exp_d.json

echo "=== 9. Experiment E: Entropy-Coded Q4 + Real-Activation Superoptimizer (§9) ==="
./target/release/latent-bench bench-exp-e --out results/exp_e.json

echo "=== 10. Full-Model SmolLM2-135M Eval & Standalone Binary (§10-13) ==="
./target/release/latent-bench bench-full-model --out results/full_model.json

echo "=== 11. Export CSV tables & SVG visualizations ==="
python3 scripts/generate_charts_and_csv.py

echo "Done! Results in experiments/model-compiler/results/"
