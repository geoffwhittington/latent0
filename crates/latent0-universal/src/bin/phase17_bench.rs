//! Phase 17 Benchmark Runner — Whole-Model Cryptographic Compiler & Shard Format v4 (`phase17-bench`).

use anyhow::Result;
use latent0_pkshard::phase17_whole_model_compiler::run_full_phase17_suite;
use std::path::PathBuf;

fn main() -> Result<()> {
    let out_dir = PathBuf::from("results/phase17_runs");
    std::fs::create_dir_all(&out_dir)?;

    println!("=== Latent0 Phase 17: Whole-Model Cryptographic Compiler & Shard Format v4 ===");
    let summary = run_full_phase17_suite()?;

    println!("\n[1] Whole-Model 5-Pass Compilation + DP Optimal Bootstrapping Placement:");
    for m in &summary.whole_model_compilations {
        println!(
            "  {:36} | depth {:3}->{:3} | rot {:4}->{:4} | resc {:4}->{:4} | boot Greedy={:3} -> DP={:3} ({:+.1}%)",
            m.model_id,
            m.depth_before,
            m.depth_after_folding,
            m.rotations_before_cse,
            m.rotations_after_cse,
            m.rescales_before_lazy,
            m.rescales_after_lazy,
            m.greedy_bootstrap_ct_ops,
            m.dp_optimal_bootstrap_ct_ops,
            -m.dp_bootstrap_savings_pct,
        );
    }

    println!("\n[2] 12-Objective Automated Pareto Frontier:");
    for p in &summary.pareto_candidates {
        println!(
            "  {:30} | pareto={:<5} | workers={} | lat={:7.1}ms | wire={:7.1}KB | Q-bits={:5.1} | {}",
            p.backend_id,
            p.pareto_optimal,
            p.workers_required,
            p.latency_ms,
            p.wire_kb_per_req,
            p.quantum_security_bits,
            p.verdict,
        );
    }

    let s = &summary.shard_v4_verification;
    println!(
        "\n[3] Shard Format v4 ({}): bytes={} | 64B_align_off={} | repro={} | ed25519={} | tamper_rej={} | dedup={}->{} | multi_tenant_reuse={}",
        s.magic,
        s.shard_bytes,
        s.weights_64b_aligned_offset,
        s.deterministic_reproducible,
        s.ed25519_verified,
        s.tamper_rejected,
        s.dedup_constants_input,
        s.dedup_constants_stored,
        s.reusable_across_two_tenants_with_distinct_eval_keys,
    );

    let json_path = out_dir.join("phase17_whole_model_compiler.json");
    std::fs::write(&json_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\nWrote {}", json_path.display());
    Ok(())
}
