//! Phase 8 Benchmark: Virtual Models (Laya Router), Progressive Compiled Model Families
//! (Q4 base + Q4 residual), and Exact Speculative Decoding vs Approximate Confidence Escalation
//! on REAL SmolLM2-135M + SmolLM2-360M + convaiinnovations/laya checkpoints!

use anyhow::Result;
use ed25519_dalek::SigningKey;
use latent0::model::load_public_model;
use latent0_universal::ir::SecurityMode;
use latent0_universal::laya::{CompiledLayaEngine, DEFAULT_LAYA_MODEL};
use latent0_universal::virtual_models::{
    RoutingPolicy, benchmark_adaptive_decoding, compile_progressive_weight_family,
    resolve_virtual_model,
};
use std::path::Path;

fn main() -> Result<()> {
    let out_dir = Path::new("results/phase8_runs");
    std::fs::create_dir_all(out_dir)?;
    let sk = SigningKey::from_bytes(&[0x88u8; 32]);

    // 1. Virtual Model Routing via REAL Laya inside trusted API boundary
    eprintln!("=== [1/3] Virtual Model Routing via Real Laya System One ===");
    let laya = CompiledLayaEngine::load_and_compile(DEFAULT_LAYA_MODEL, &sk)?;
    let test_prompts = [
        ("latent0-auto", "What is the capital of France?", None, RoutingPolicy::default()),
        ("latent0-auto", "Prove that there are infinitely many primes congruent to 3 mod 4 and implement a lock-free B-tree in Rust.", None, RoutingPolicy::default()),
        ("latent0-auto", "Generate an oil painting image of a bright red lighthouse at golden sunset.", None, RoutingPolicy::default()),
        ("latent0-auto", "Classify whether this customer email is spam or legitimate billing support.", None, RoutingPolicy::default()),
        ("latent0-private", "Generate an image of a lighthouse at sunset", None, RoutingPolicy::default()),
        ("latent0-auto", "Prove Fermat's Little Theorem and write Rust code", None, RoutingPolicy { max_cost_tier: 1, ..Default::default() }),
        ("HuggingFaceTB/SmolLM2-135M-Instruct", "Complex proof that must NOT be silently substituted", None, RoutingPolicy::default()),
    ];
    let mut routing_results = Vec::new();
    for (req_model, prompt, sec, pol) in test_prompts {
        let dec = resolve_virtual_model(req_model, prompt, sec, &pol, Some(&laya))?;
        eprintln!(
            "  req={:<36} -> resolved={:<38} mode={:?} laya={:?} ({:.1}ms) override={:?}",
            dec.requested_model, dec.resolved_model, dec.resolved_security_mode,
            dec.laya_route_choice, dec.router_latency_ms, dec.policy_override_reason
        );
        routing_results.push(dec);
    }
    drop(laya);

    // 2. Progressive Compiled Model Families (SmolLM2-135M real weights: Q4 base + Q4 residual!)
    eprintln!("=== [2/3] Progressive Compiled Family (SmolLM2-135M Q4 Base + Q4 Residual) ===");
    let m135 = load_public_model("HuggingFaceTB/SmolLM2-135M-Instruct")?;
    let w_gate = m135.transformer.layers[0].gate.flatten_all()?.to_vec1::<f32>()?;
    let (gr, gc) = m135.transformer.layers[0].gate.dims2()?;
    let (base_art, ref_art, prog_rep) = compile_progressive_weight_family(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model.layers.0.mlp.gate_proj.weight",
        &w_gate,
        gr,
        gc,
        &sk,
    )?;
    base_art.save(&out_dir.join("smollm2_q4_base.l0art"))?;
    ref_art.save(&out_dir.join("smollm2_q4_residual.l0art"))?;
    eprintln!(
        "  gate_proj [{}x{}]: fp32={} B | Q4_base={} B (err={:.5}) | +Q4_resid={} B (err={:.5}, {:.1}x lower!) | saved {:.1}% vs separate Q4+Q8",
        gr, gc, prog_rep.fp32_bytes, prog_rep.base_q4_bytes, prog_rep.base_rel_frob_error,
        prog_rep.progressive_total_bytes, prog_rep.refined_rel_frob_error,
        prog_rep.error_reduction_factor, prog_rep.storage_saved_vs_separate_pct
    );

    // 3. Adaptive Inference: Exact Speculative Decoding (K=4) vs Approximate Confidence Escalation
    eprintln!("=== [3/3] Adaptive Decoding (SmolLM2-135M draft -> SmolLM2-360M target) ===");
    let m360 = load_public_model("HuggingFaceTB/SmolLM2-360M-Instruct")?;
    let cmp = benchmark_adaptive_decoding(
        &m135,
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        &m360,
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "The capital of France is Paris, which is famous for",
        24,
        4,
    )?;
    assert!(
        cmp.exact_speculative_exact_match,
        "Exact speculative decoding MUST match target-only output 100%!"
    );
    eprintln!(
        "  Target-Only (360M):  {:.1} ms ({:.2} tok/s) -> {:?}",
        cmp.target_only_ms, cmp.target_only_tok_s, cmp.target_only_text
    );
    eprintln!(
        "  Exact Speculative:   {:.1} ms ({:.2} tok/s, {:.2}x) accept={:.1}% exact_match={} -> {:?}",
        cmp.exact_speculative_ms, cmp.exact_speculative_tok_s, cmp.exact_speculative_speedup_vs_target,
        cmp.exact_speculative_acceptance_rate * 100.0, cmp.exact_speculative_exact_match, cmp.exact_speculative_text
    );
    eprintln!(
        "  Approx Confidence:   {:.1} ms ({:.2} tok/s, {:.2}x) escalate={:.1}% agree={:.1}% -> {:?}",
        cmp.approx_confidence_ms, cmp.approx_confidence_tok_s, cmp.approx_confidence_speedup_vs_target,
        cmp.approx_confidence_escalation_rate * 100.0, cmp.approx_confidence_token_agreement_vs_target * 100.0,
        cmp.approx_confidence_text
    );

    let report = serde_json::json!({
        "virtual_model_routing": routing_results,
        "progressive_family": prog_rep,
        "adaptive_decoding": cmp,
        "coordinator_data_plane_bytes": 0,
    });
    let out_json = out_dir.join("phase8_adaptive.json");
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
    eprintln!("=== Phase 8 benchmark complete! Wrote {} ===", out_json.display());
    let _ = SecurityMode::NativeLocal;
    Ok(())
}
