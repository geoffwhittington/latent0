//! Phase 16 Benchmark Runner — Complete Encrypted End-to-End Inference (`phase16-bench`).

use anyhow::Result;
use latent0_universal::phase16_complete_fhe::run_full_phase16_suite;
use std::path::PathBuf;

fn main() -> Result<()> {
    let out_dir = PathBuf::from("results/phase16_runs");
    std::fs::create_dir_all(&out_dir)?;

    println!("=== Latent0 Phase 16: Complete Encrypted End-to-End Inference ===");
    let summary = run_full_phase16_suite()?;

    println!(
        "\n[1] Mamba-130M 24-Layer Native vs Polynomial-Circuit (64-tok eval, ZERO retraining):"
    );
    println!(
        "  Native PPL={:.3} | Poly PPL={:.3} (delta={:+.2}%) | Top1={:.1}% | Top5={:.1}% | MaxLogitErr={:.3} | Stable={}",
        summary.mamba_24layer_quality.native_perplexity_64tok,
        summary.mamba_24layer_quality.poly_perplexity_64tok,
        summary.mamba_24layer_quality.perplexity_delta_pct,
        summary.mamba_24layer_quality.top1_agreement_pct,
        summary.mamba_24layer_quality.top5_agreement_pct,
        summary.mamba_24layer_quality.max_abs_logit_error,
        summary.mamba_24layer_quality.poly_64tok_stable,
    );
    println!(
        "  Prompt: \"{}\"\n    Native: \"{}\"\n    Poly  : \"{}\"",
        summary.mamba_24layer_quality.prompt,
        summary.mamba_24layer_quality.native_generated.replace('\n', "\\n"),
        summary.mamba_24layer_quality.poly_generated.replace('\n', "\\n"),
    );

    println!("\n[2] Mamba-130M Single-Worker RNS-CKKS Encrypted Execution (All 5 Modes):");
    let mf = &summary.mamba_single_worker_fhe;
    println!(
        "  PQ Security: {:.1}b classical / {:.1}b quantum | Mode1={:.2}ms (err={:.2e}) | Mode2={:.2}ms/tok | Mode4_Turn2_err={:.2e} | Mode5_TCP_Mig={}B ({:.2}ms, WorkerB_err={:.2e})",
        mf.security_estimate.classical_core_svp_bits,
        mf.security_estimate.quantum_core_svp_bits,
        mf.mode1_single_layer_fhe_ms,
        mf.mode1_max_abs_err_vs_poly_fp64,
        mf.mode2_per_token_fhe_block_ms,
        mf.mode4_turn2_max_abs_err,
        mf.mode5_tcp_migration_bytes,
        mf.mode5_tcp_migration_ms,
        mf.mode5_post_migration_worker_b_max_abs_err,
    );
    println!(
        "  Mode3 EncArgmax(K=8): {:.2}ms match={} pir_err={:.2e} | Bootstrap1={:.1}ms -> Est 24L CPU={:.1}s/tok, RTX4090~={:.2}s/tok",
        mf.mode3_encrypted_sampling.measured_k8_encrypted_argmax_ms,
        mf.mode3_encrypted_sampling.exact_argmax_matched,
        mf.mode3_encrypted_sampling.encrypted_pir_embed_max_err,
        mf.bootstrapping_bench.measured_single_refresh_ms_cpu,
        mf.bootstrapping_bench.est_24layer_full_fhe_cpu_sec_per_token,
        mf.bootstrapping_bench.est_24layer_full_fhe_rtx4090_sec_per_token,
    );

    println!("\n[3] BGE-small-en-v1.5 (12L BERT) Encrypted Embedding & Reranking:");
    let b = &summary.bge_small_encrypted;
    println!(
        "  Native={:.1}ms | MPC2P={:.1}ms | SingleWorkerFHE={:.1}ms (cos={:.6}, L2={:.2e}) | EncRerank={:.2}ms (max_err={:.2e}, top1_match={}, MRR@5={:.2})",
        b.native_embed_ms,
        b.mpc2p_embed_ms,
        b.single_worker_fhe_embed_ms,
        b.single_worker_fhe_cosine_vs_native,
        b.single_worker_fhe_max_l2_err,
        b.encrypted_rerank_ms,
        b.encrypted_rerank_scores_max_err,
        b.encrypted_rerank_top1_matches_native,
        b.poly_12layer_mrr_at_5,
    );

    println!("\n[4] Laya System One Decision Model (Native vs MPC2P vs SingleWorkerFHE):");
    let l = &summary.laya_encrypted;
    println!(
        "  Native={:.1}ms | MPC2P={:.1}ms | SingleWorkerFHE={:.1}ms | ChoiceAgree={:.1}% | MaxProbDiff={:.2e} | Brier={:.2e} | ECE={:.2e}",
        l.native_ms,
        l.mpc2p_ms,
        l.single_worker_fhe_ms,
        l.choice_agreement_pct,
        l.max_prob_diff_fhe_vs_native,
        l.brier_score_native_vs_fhe,
        l.ece_native_vs_fhe,
    );

    let json_path = out_dir.join("phase16_complete_encrypted_inference.json");
    std::fs::write(&json_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\nWrote {}", json_path.display());
    Ok(())
}
