//! Phase 13 Benchmark Runner (`phase13-bench`):
//! Runs Host Secure Kernel Microbenchmarks, Cross-Arch Contract Verification, Adaptive Multi-Model
//! Cooperation Analysis, Large-Model Scaling Audit (7B->106B), and Network Economic Simulator (10..100K)!
//! Emits `results/phase13_runs/phase13_hw_adaptive_netsim.json`.

use anyhow::Result;
use latent0_universal::phase13_hw_adaptive_sim::{
    AdaptiveCooperationRow, HardwareSecureKernelBench, LargeModelScalingRow, NetworkSimulationRow,
    bench_host_secure_kernels, build_adaptive_cooperation_analysis, build_large_model_scaling_audit,
    run_network_economic_simulator,
};
use serde::Serialize;

#[derive(Serialize)]
struct Phase13Report {
    hardware_secure_kernels: HardwareSecureKernelBench,
    adaptive_cooperation: Vec<AdaptiveCooperationRow>,
    large_model_scaling: Vec<LargeModelScalingRow>,
    network_economic_simulator: Vec<NetworkSimulationRow>,
}

fn main() -> Result<()> {
    println!("=== Phase 13.1: Tested Host Secure Kernel Microbenchmarks & Cross-Arch Wire Contract ===");
    let hw = bench_host_secure_kernels();
    println!(
        "Host: {} ({}) | Z128 576x576 matvec={:.2}ms ({:.2} GOPS) | RSS3P 18944 mul={:.3}ms | LE wire contract={}",
        hw.tested_host_cpu, hw.tested_host_isa, hw.z128_ring_matvec_576x576_ms,
        hw.z128_ring_matvec_gops, hw.rss3p_mul_18944_ms, hw.cross_arch_little_endian_contract_verified
    );

    println!("\n=== Phase 13.2: Adaptive Multi-Model Cooperation ===");
    let adapt = build_adaptive_cooperation_analysis();
    for a in &adapt {
        println!(
            "{:<58} | exact_dist={:<5} | kv_reuse={:<5} | 30ms_speedup={:.2}x",
            a.strategy, a.preserves_exact_target_distribution, a.kv_cache_reusable_across_models, a.est_net_speedup_30ms_wan_x
        );
    }

    println!("\n=== Phase 13.3: Large-Model Scaling Audit (7B -> 106B MoE) ===");
    let large = build_large_model_scaling_audit();
    for l in &large {
        println!(
            "{:<35} | cached={:<5} | {:.1}B/{:.1}B | Q4={:5.2}GiB BP3={:5.2}GiB | islands(16G)={} | {}",
            l.model_id, l.cached_locally_verified, l.total_params_b, l.active_params_b,
            l.q4_artifact_gib, l.bp3_artifact_gib, l.min_islands_for_16gb_workers, l.evidence_class
        );
    }

    println!("\n=== Phase 13.4: Network Economic Simulator (10 -> 100,000 Contributors) ===");
    let sim = run_network_economic_simulator();
    for s in &sim {
        println!(
            "{:>7} nodes | {:>3} metros | {:>5} RSS3P islands | {:>5} conc 7B | {:>9.0} Laya dec/s | 7B=${:5.2}/1M tok | Laya=${:4.2}/1M dec | worker=${:5.1}/mo",
            s.total_contributors, s.metro_regions_covered, s.formed_independent_rss3p_islands,
            s.concurrent_7b_protected_streams, s.concurrent_laya_protected_decisions_per_s,
            s.est_7b_cost_per_1m_tokens_usd, s.est_laya_cost_per_1m_decisions_usd, s.avg_monthly_worker_earnings_usd
        );
    }

    std::fs::create_dir_all("results/phase13_runs")?;
    let report = Phase13Report {
        hardware_secure_kernels: hw,
        adaptive_cooperation: adapt,
        large_model_scaling: large,
        network_economic_simulator: sim,
    };
    std::fs::write(
        "results/phase13_runs/phase13_hw_adaptive_netsim.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Wrote results/phase13_runs/phase13_hw_adaptive_netsim.json");
    Ok(())
}
