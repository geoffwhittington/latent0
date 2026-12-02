//! Phase 11 Benchmark Runner (`phase11-bench`):
//! Runs Pareto Discovery, `N=8192` >=128-bit PQ Leveled CKKS, Weight-Aware Granite MoE +
//! Oblivious Private PIR Selection (with Matched Random Control), Progressive Q4->Q8 KV-Reuse Audit,
//! and Pretrained Model Suitability DB across all cached checkpoints!
//! Emits `results/phase11_runs/phase11_discovery_moe_suitability.json`.

use anyhow::Result;
use latent0_universal::phase11_compiler_discovery::{
    CkksN8192Bench, CompiledCircuitCandidate, ModelSuitabilityEntry, ProgressiveKvReuseAudit,
    WeightAwareMoeReport, bench_ckks_n8192_pq, build_pretrained_model_suitability_db,
    run_compiler_pareto_discovery, run_progressive_kv_reuse_audit,
    run_weight_aware_moe_and_oblivious_pir,
};
use serde::Serialize;

#[derive(Serialize)]
struct Phase11Report {
    pareto_frontier: Vec<CompiledCircuitCandidate>,
    ckks_n8192_pq: CkksN8192Bench,
    weight_aware_moe_oblivious_pir: WeightAwareMoeReport,
    progressive_kv_reuse_audit: ProgressiveKvReuseAudit,
    model_suitability_db: Vec<ModelSuitabilityEntry>,
}

fn main() -> Result<()> {
    println!("=== Phase 11.1: Automated Cryptographic Compiler Pareto Discovery ===");
    let pareto = run_compiler_pareto_discovery();
    for c in &pareto {
        println!(
            "{:<38} | pareto={:<5} | wan={:6.3} MB | wan_rds={:3} | prep={:6.1} MB | 30ms={:5.2} t/s | dPPL={:+.1}%",
            c.candidate_id, c.pareto_optimal, c.wan_wire_mb_per_tok, c.critical_path_rounds_wan,
            c.offline_prep_mb, c.est_tok_s_wan_30ms, c.quality_ppl_delta_pct
        );
    }

    println!("\n=== Phase 11.2: Real N=8192 (>256-bit Classical & Quantum Core-SVP) Non-Interactive CKKS ===");
    let ckks8 = bench_ckks_n8192_pq()?;
    println!(
        "CKKS N={} Q=2^{}: classical={:.1}b quantum={:.1}b | in={:.1} KiB -> out={:.1} KiB | RLK={:.1} KiB | lin={:.2} ms | poly={:.2} ms | max_err={:.2e} | cos={:.6}",
        ckks8.ring_degree_n, ckks8.log2_q, ckks8.security_estimate.classical_core_svp_bits,
        ckks8.security_estimate.quantum_core_svp_bits, ckks8.input_ct_bytes as f64 / 1024.0,
        ckks8.output_ct_bytes as f64 / 1024.0, ckks8.rlk_bytes as f64 / 1024.0,
        ckks8.eval_linear_ntt_ms, ckks8.eval_polysilu2_ms, ckks8.max_abs_err, ckks8.cosine_vs_fp64
    );

    println!("\n=== Phase 11.3: Weight-Aware MoE + Oblivious Private PIR Selection + Matched Random Control ===");
    let moe = run_weight_aware_moe_and_oblivious_pir()?;
    println!("{}", moe.verdict);

    println!("\n=== Phase 11.4: Progressive Q4->Q8 KV-Cache Reuse Honesty Audit ===");
    let kv_audit = run_progressive_kv_reuse_audit()?;
    println!("{}", kv_audit.honest_conclusion);

    println!("\n=== Phase 11.5: Pretrained Model Suitability Database ({} Models) ===", 15);
    let db = build_pretrained_model_suitability_db();
    for m in &db {
        println!(
            "{:<42} | {:<21} | {:>7.0}M/{:>6.0}M | rds={:4} | v10={:6.2} MB | rss={:5.2} MB | ctxB={:6} | {}",
            m.model_id, m.family, m.total_params_m, m.active_params_m,
            m.est_2pc_rounds_exact, m.est_v10_wire_mb_per_tok, m.est_rss3p_wire_mb_per_link,
            m.context_dependent_kv_wire_bytes_per_ctx_tok, m.data_source
        );
    }

    std::fs::create_dir_all("results/phase11_runs")?;
    let report = Phase11Report {
        pareto_frontier: pareto,
        ckks_n8192_pq: ckks8,
        weight_aware_moe_oblivious_pir: moe,
        progressive_kv_reuse_audit: kv_audit,
        model_suitability_db: db,
    };
    std::fs::write(
        "results/phase11_runs/phase11_discovery_moe_suitability.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Wrote results/phase11_runs/phase11_discovery_moe_suitability.json");
    Ok(())
}
