//! Phase 20 Benchmark & Sustained Soak Runner (`phase20-bench`).
//! Usage: `./target/release/phase20-bench [soak_secs]` (default: 10s local soak; pass 3600 / 86400 via scripts/soak-test.sh!)

use anyhow::Result;
use latent0_pkshard::phase20_security_reliability::run_full_phase20_suite;
use std::path::PathBuf;

fn main() -> Result<()> {
    let soak_secs: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let out_dir = PathBuf::from("results/phase20_runs");
    std::fs::create_dir_all(&out_dir)?;

    println!("=== Latent0 Phase 20: Security Audit, FHE Integrity, 10 Chaos Scenarios & {soak_secs}s Live Soak ===");
    let summary = run_full_phase20_suite(soak_secs)?;

    println!("\n[1] Cryptographic Parameter Audit (ADPS16 Classical & Quantum Core-SVP):");
    for p in &summary.crypto_audit.parameter_sets {
        println!(
            "  {:38} | N={:5} L={} logQ={:3} | C={:5.1}b Q={:5.1}b | prod={}",
            p.profile,
            p.ring_n,
            p.limbs,
            p.log2_q,
            p.security.classical_core_svp_bits,
            p.security.quantum_core_svp_bits,
            p.production_approved,
        );
    }
    println!(
        "  IND-CPA zero-overlap={} | replay_rej={} | bucket_pad={} | 64-turn max_err={:.2e}",
        summary.crypto_audit.ind_cpa_distinct_nonces_zero_residue_overlap,
        summary.crypto_audit.replay_nonce_rejected,
        summary.crypto_audit.fixed_bucket_traffic_padding_verified,
        summary.crypto_audit.noise_budget_64_turns_max_err,
    );

    let fi = &summary.fhe_integrity;
    println!(
        "\n[2] Encrypted-Domain Probabilistic Integrity:\n  Honest canary ok={} (err={:.2e}) | Malicious tamper caught={} (err={:.2e}) | Homomorphic checksum ok={} | Tamper caught={}",
        fi.honest_execution_passed,
        fi.honest_canary_max_err,
        fi.malicious_tamper_detected,
        fi.tampered_canary_err,
        fi.homomorphic_linear_checksum_passed,
        fi.malicious_linear_checksum_caught,
    );

    println!("\n[3] 10-Scenario Chaos & Fault-Injection Suite:");
    for c in &summary.chaos_scenarios {
        println!(
            "  [{:2}] {:46} | pass={:<5} | conf_ok={:<5} | {}",
            c.id, c.scenario, c.passed, c.confidentiality_preserved, c.detail
        );
    }

    let sk = &summary.soak_test;
    println!(
        "\n[4] Live Sustained Soak Test ({:.1}s, concurrency={}):\n  reqs={} ok={} fail={} ({:.2}%) | P50={:.2}ms P95={:.2}ms P99={:.2}ms | {:.1} req/s | RSS {}->{} KiB (delta {:+} KiB, leak={})",
        sk.duration_secs,
        sk.concurrency,
        sk.total_encrypted_requests,
        sk.succeeded_requests,
        sk.failed_requests,
        sk.success_rate_pct,
        sk.p50_ms,
        sk.p95_ms,
        sk.p99_ms,
        sk.throughput_req_s,
        sk.rss_start_kib,
        sk.rss_end_kib,
        sk.rss_delta_kib,
        sk.memory_leak_detected,
    );

    let path = out_dir.join("phase20_security_reliability.json");
    std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;
    println!("\nWrote {}", path.display());
    Ok(())
}
