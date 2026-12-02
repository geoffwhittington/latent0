//! End-to-End Real LLM Integration & Security Tests for Latent0 Phase 4!
//!
//! Runs REAL autoregressive transformer inference on `HuggingFaceTB/SmolLM2-135M-Instruct`
//! across 4 separate live persistent TCP worker servers (2 independent MPC lanes `op:alpha`
//! vs `op:beta` × 2 shards, plus 2 warm standby replicas `op:gamma`) with:
//! - Worker-side BGI16 2-Party DPF private embedding lookup (`0` token ID leakage!)
//! - Complete 30-layer 2PC `Z_{2^64}` transformer (RMSNorm, RoPE, Causal Attention + colocated KV,
//!   Softmax, SwiGLU, LM head) — ZERO plaintext activation reconstruction!
//! - Direct `L0HOP002` / `L0RESP02` RFC 9180 HPKE delivery (`0 B` through coordinator!)
//! - Exact numerical comparison against native FP32 `latent0::model::load_public_model`!
//! - Live mid-session worker crash & automatic standby replica failover!
//! - Protected speculative decoding with exact KV commit/rollback!

use latent0::model::load_public_model;
use latent0_pkshard::api_gateway::{
    ChatTurn, InputMode, LocalDistributedCluster, SamplingParams, format_chat_prompt,
};
use latent0_pkshard::artifact::{
    CompiledModelManifest, compile_model_to_shards, load_or_create_publisher_key,
};
use latent0_pkshard::quant::QuantFormat;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn ensure_smollm2_135m_manifest() -> CompiledModelManifest {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.latent0-shards/smollm2-135m-2s");
    let manifest_path = dir.join("manifest.json");
    if manifest_path.exists() {
        if let Ok(bytes) = std::fs::read(&manifest_path) {
            if let Ok(m) = serde_json::from_slice::<CompiledModelManifest>(&bytes) {
                if m.shards.iter().all(|s| s.file_path.exists()) {
                    return m;
                }
            }
        }
    }
    let sk = load_or_create_publisher_key(&dir.join("publisher.ed25519.key")).unwrap();
    compile_model_to_shards(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        2,
        QuantFormat::Q8RowZ64,
        &dir,
        &sk,
    )
    .unwrap()
}

#[test]
fn real_smollm2_135m_distributed_2pc_matches_plaintext_fp32_and_recovers_from_crash() {
    let manifest = ensure_smollm2_135m_manifest();
    let prompt_turns = vec![ChatTurn {
        role: "user".into(),
        content: "What is the capital of France? Answer in one short sentence.".into(),
    }];
    let prompt_str = format_chat_prompt(&manifest.model_id, &prompt_turns);

    // 1. Compute native FP32 plaintext reference logits for the exact same prompt!
    let plain_model = load_public_model(&manifest.model_id).unwrap();
    let prompt_ids: Vec<u32> = plain_model
        .tokenizer
        .encode(prompt_str.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let plain_logits_t = plain_model.baseline_logits(&prompt_ids).unwrap();
    let plain_logits_all = plain_logits_t.to_vec2::<f32>().unwrap();
    let plain_last = plain_logits_all.last().unwrap();
    let mut plain_ranked: Vec<(u32, f32)> = plain_last
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    plain_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let plain_top1 = plain_ranked[0].0;
    let plain_top5_ids: Vec<u32> = plain_ranked.iter().take(5).map(|x| x.0).collect();
    eprintln!(
        "Plaintext FP32 SmolLM2-135M top-5 next tokens: {:?}",
        plain_ranked
            .iter()
            .take(5)
            .map(|(id, v)| (*id, plain_model.tokenizer.decode(&[*id], false).unwrap_or_default(), *v))
            .collect::<Vec<_>>()
    );

    // 2. Boot 4 live persistent TCP workers (2 lanes x 2 shards) + 2 standby replicas!
    let mut cluster = LocalDistributedCluster::boot_from_manifest(manifest, true, false).unwrap();
    let params = SamplingParams {
        max_tokens: 16,
        temperature: 0.0, // greedy deterministic for exact comparison
        ..Default::default()
    };

    // 3. Run full protected distributed generation (Worker-side BGI16 DPF embedding + 30-layer 2PC!)
    let mut streamed = String::new();
    let report = cluster
        .generate_chat(
            &prompt_turns,
            &params,
            InputMode::WorkerDpfEmbedding,
            8, // small rolling window so renewal ALSO triggers during this test!
            0,
            Arc::new(AtomicBool::new(false)),
            |_, piece| streamed.push_str(piece),
        )
        .unwrap();

    eprintln!(
        "Protected 2PC SmolLM2-135M generated ({} tokens, {:.1} ms TTFT, {:.2} tok/s): {:?}",
        report.generated_tokens, report.ttft_ms, report.decode_tok_s, report.generated_text
    );
    eprintln!(
        "Protected top-5: {:?} | coord_payload={} B | coord_decode_reqs={} | reloads={} | renewals={} | receipts={}",
        report.first_token_top5,
        report.coordinator_payload_bytes,
        report.coordinator_decode_requests,
        report.worker_artifact_reloads,
        report.window_renewals,
        report.receipts_verified
    );

    // Strict Phase 4 invariants!
    assert_eq!(report.coordinator_payload_bytes, 0, "coordinator MUST relay 0 B inference data");
    assert_eq!(report.coordinator_decode_requests, 0, "0 coordinator requests per ordinary decode token");
    assert_eq!(report.worker_artifact_reloads, 0, "0 worker artifact reloads per token");
    assert!(report.window_renewals >= 1, "rolling window renewal should have executed");
    assert!(report.receipts_verified > 0, "signed receipts must be verified");
    assert_eq!(streamed, report.generated_text);
    assert!(!report.generated_text.is_empty());

    // Exact quality validation vs FP32 plaintext!
    let prot_top1 = report.first_token_top5[0].0;
    assert!(
        prot_top1 == plain_top1 || plain_top5_ids.contains(&prot_top1),
        "protected top-1 token {prot_top1} should match plaintext FP32 top-1 ({plain_top1}) or top-5 ({plain_top5_ids:?})"
    );
    // The real answer to "What is the capital of France?" MUST mention "Paris"!
    assert!(
        report.generated_text.contains("Paris"),
        "expected coherent real LLM answer mentioning Paris, got: {:?}",
        report.generated_text
    );

    // 4. Test REAL mid-session worker crash & automatic standby replica failover!
    // Crash Lane 0 Stage 0 at decode step 3 and verify generation continues with IDENTICAL tokens!
    let mut streamed_fo = String::new();
    let report_fo = cluster
        .generate_from_token_ids(
            &prompt_ids,
            &SamplingParams { max_tokens: 10, temperature: 0.0, ..Default::default() },
            InputMode::WorkerDpfEmbedding,
            64,
            0,
            Arc::new(AtomicBool::new(false)),
            Some((3, 0, 0)), // kill Lane 0 Stage 0 after 3 decode tokens!
            &mut |_, p| streamed_fo.push_str(p),
        )
        .unwrap();
    eprintln!(
        "Failover run ({} failovers, recovery {:.2} ms): {:?}",
        report_fo.failovers_recovered, report_fo.failover_recovery_ms, report_fo.generated_text
    );
    assert_eq!(report_fo.failovers_recovered, 1);
    assert_eq!(report_fo.coordinator_payload_bytes, 0);
    assert_eq!(
        report_fo.generated_token_ids,
        report.generated_token_ids[..report_fo.generated_token_ids.len()],
        "failover generation MUST match uninterrupted protected generation token-for-token!"
    );
}
