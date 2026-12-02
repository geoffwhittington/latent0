//! Phase 19 Benchmark Runner (`phase19-bench`).

use anyhow::Result;
use latent0_universal::phase19_network_scheduler::run_full_phase19_suite;
use std::path::PathBuf;

fn main() -> Result<()> {
    let out_dir = PathBuf::from("results/phase19_runs");
    std::fs::create_dir_all(&out_dir)?;

    println!("=== Latent0 Phase 19: Adaptive Distributed Network & Enterprise Federated Pools ===");
    let summary = run_full_phase19_suite()?;

    println!(
        "\n[1] 11-Criterion Scheduler:\n  FHE remote single-worker: {:?} (pair_req={}, metro_req={})\n  MPC distinct operators:   {:?} (same_op_rejected={})",
        summary.fhe_single_remote_worker_decision.assigned_workers,
        summary.fhe_single_remote_worker_decision.required_operator_pair,
        summary.fhe_single_remote_worker_decision.required_metro_colocation,
        summary.mpc_distinct_operator_decision.assigned_workers,
        summary.mpc_same_operator_rejected,
    );

    let p = &summary.multi_worker_pipeline;
    println!(
        "\n[2] Live 3-Worker Sequential Encrypted TCP Pipeline (Worker 1 -> Worker 2 -> Worker 3):\n  coord_bytes={} | plaintext_reconstructions={} | tcp_bytes={} | ms={:.2} | err={:.2e} | crash_failover_ok={} (err={:.2e})",
        p.coordinator_data_plane_bytes,
        p.intermediate_plaintext_reconstructions,
        p.total_p2p_tcp_bytes,
        p.end_to_end_pipeline_ms,
        p.output_max_abs_err,
        p.worker2_crash_failover_succeeded,
        p.post_failover_output_max_abs_err,
    );

    println!("\n[3] FHE vs CompactMpcV10 Network Crossover Curve:");
    for c in &summary.network_crossover_curve {
        println!(
            "  {:32} | RTT={:5.1}ms | FHE_tot={:6.1}ms | MPC_tot={:7.1}ms | winner={}",
            c.profile, c.rtt_ms, c.single_worker_fhe_total_est_gpu_ms, c.compact_mpc_v10_total_ms, c.faster_backend
        );
    }

    let e = &summary.enterprise_pool_security;
    println!(
        "\n[4] Enterprise Federated Pools Adversarial Security:\n  priv_ok={} cross_org_denied={} region_denied={} revoked_denied={} credit_denied={} audit_entries={} chain_valid={}",
        e.authorized_private_dispatch_ok,
        e.cross_org_breach_denied,
        e.wrong_region_denied,
        e.revoked_worker_denied,
        e.credit_exhaustion_denied,
        e.audit_chain_entries,
        e.audit_chain_tamper_free,
    );

    let path = out_dir.join("phase19_adaptive_network.json");
    std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;
    println!("\nWrote {}", path.display());
    Ok(())
}
