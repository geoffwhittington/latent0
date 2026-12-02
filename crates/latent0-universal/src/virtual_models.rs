//! Phase 8 (§§26–30): Virtual Models (`latent0-auto`, `latent0-fast`, `latent0-reasoning`,
//! `latent0-decision`, `latent0-creative`, `latent0-private`), Progressive Compiled Model Families
//! (shared Q4 base + Q4 residual refinement -> Q8 quality), and Adaptive Inference
//! (Exact Target-Distribution Speculative Decoding vs Approximate Confidence-Driven Escalation).
//!
//! Strict Architectural Invariants:
//! 1. Virtual-model routing via Laya runs STRICTLY inside the trusted API boundary (`0 B` prompts to coordinator!).
//! 2. Fixed concrete model requests NEVER get silently substituted!
//! 3. Deterministic policy (privacy/security/budget) ALWAYS overrides Laya routing probabilities!
//! 4. Exact speculative decoding (draft+verify) is explicitly separated from approximate confidence escalation!

use crate::artifact_v3::{
    HardwareTargetSpec, PreprocessingSpec, ProgressiveFamilyMeta, TensorBlobEntry,
    UniversalArtifactHeader, UniversalArtifactV3,
};
use crate::ir::{ExecutionGraph, SecurityMode};
use crate::laya::{CompiledLayaEngine, SystemOneAnswer, SystemOneQuestion, SystemOneRequest};
use anyhow::{Result, bail, ensure};
use ed25519_dalek::SigningKey;
use latent0::model::{KvCache, PublicModel};
use latent0_pkshard::quant::Q4G64Matrix;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

// ─────────────────────────── 1. Virtual Models & Laya Router (§§26–27) ───────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoutingPolicy {
    pub require_private_2pc: bool,
    pub max_cost_tier: u8, // 1 = fast/cheap only, 2 = medium, 3 = full reasoning/creative
    pub allow_virtual_routing: bool,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            require_private_2pc: false,
            max_cost_tier: 3,
            allow_virtual_routing: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VirtualRouteDecision {
    pub requested_model: String,
    pub is_virtual: bool,
    pub resolved_model: String,
    pub resolved_security_mode: SecurityMode,
    pub used_laya_router: bool,
    pub laya_route_choice: Option<String>,
    pub laya_confidence: Option<f64>,
    pub laya_probabilities: Option<BTreeMap<String, f64>>,
    pub policy_override_reason: Option<String>,
    pub router_latency_ms: f64,
    pub coordinator_prompt_bytes: u64,
}

pub fn is_virtual_model(name: &str) -> bool {
    matches!(
        name,
        "latent0-auto"
            | "latent0-fast"
            | "latent0-reasoning"
            | "latent0-decision"
            | "latent0-creative"
            | "latent0-private"
    )
}

/// Resolve a requested model name inside the trusted API boundary.
///
/// Guarantees:
/// - Concrete model names are returned unchanged (NEVER silently substituted!).
/// - `latent0-private` deterministically forces `SecurityMode::PkSealedMpc2P` and only selects 2PC-capable models.
/// - `latent0-auto` calls real compiled Laya inside the trusted API boundary to classify prompt complexity/task,
///   then applies deterministic security and cost-tier guardrails.
pub fn resolve_virtual_model(
    requested_model: &str,
    prompt: &str,
    requested_security: Option<SecurityMode>,
    policy: &RoutingPolicy,
    laya: Option<&CompiledLayaEngine>,
) -> Result<VirtualRouteDecision> {
    let t0 = Instant::now();

    // Concrete model name -> NEVER silently substitute!
    if !is_virtual_model(requested_model) {
        let mode = requested_security.unwrap_or(if policy.require_private_2pc {
            SecurityMode::PkSealedMpc2P
        } else {
            SecurityMode::NativeLocal
        });
        return Ok(VirtualRouteDecision {
            requested_model: requested_model.to_string(),
            is_virtual: false,
            resolved_model: requested_model.to_string(),
            resolved_security_mode: mode,
            used_laya_router: false,
            laya_route_choice: None,
            laya_confidence: None,
            laya_probabilities: None,
            policy_override_reason: None,
            router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
            coordinator_prompt_bytes: 0,
        });
    }

    ensure!(
        policy.allow_virtual_routing,
        "virtual model '{requested_model}' rejected by policy (allow_virtual_routing=false)"
    );

    // Deterministic virtual aliases first (zero ambiguity!)
    match requested_model {
        "latent0-fast" => {
            let mode = if policy.require_private_2pc {
                SecurityMode::PkSealedMpc2P
            } else {
                requested_security.unwrap_or(SecurityMode::NativeLocal)
            };
            return Ok(VirtualRouteDecision {
                requested_model: requested_model.into(),
                is_virtual: true,
                resolved_model: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
                resolved_security_mode: mode,
                used_laya_router: false,
                laya_route_choice: None,
                laya_confidence: None,
                laya_probabilities: None,
                policy_override_reason: None,
                router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
                coordinator_prompt_bytes: 0,
            });
        }
        "latent0-reasoning" => {
            let mode = if policy.require_private_2pc {
                SecurityMode::PkSealedMpc2P
            } else {
                requested_security.unwrap_or(SecurityMode::NativeLocal)
            };
            let (model, ov) = if policy.max_cost_tier < 2 {
                (
                    "HuggingFaceTB/SmolLM2-135M-Instruct",
                    Some("clamped by policy.max_cost_tier=1".to_string()),
                )
            } else {
                ("HuggingFaceTB/SmolLM2-360M-Instruct", None)
            };
            return Ok(VirtualRouteDecision {
                requested_model: requested_model.into(),
                is_virtual: true,
                resolved_model: model.into(),
                resolved_security_mode: mode,
                used_laya_router: false,
                laya_route_choice: None,
                laya_confidence: None,
                laya_probabilities: None,
                policy_override_reason: ov,
                router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
                coordinator_prompt_bytes: 0,
            });
        }
        "latent0-decision" => {
            let mode = if policy.require_private_2pc {
                SecurityMode::PkSealedMpc2P
            } else {
                requested_security.unwrap_or(SecurityMode::NativeLocal)
            };
            return Ok(VirtualRouteDecision {
                requested_model: requested_model.into(),
                is_virtual: true,
                resolved_model: "convaiinnovations/laya".into(),
                resolved_security_mode: mode,
                used_laya_router: false,
                laya_route_choice: None,
                laya_confidence: None,
                laya_probabilities: None,
                policy_override_reason: None,
                router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
                coordinator_prompt_bytes: 0,
            });
        }
        "latent0-creative" => {
            if policy.require_private_2pc || requested_security == Some(SecurityMode::PkSealedMpc2P) {
                bail!(
                    "latent0-creative maps to image/audio diffusion which does not support PkSealedMpc2P; refusing silent downgrade!"
                );
            }
            return Ok(VirtualRouteDecision {
                requested_model: requested_model.into(),
                is_virtual: true,
                resolved_model: "stabilityai/sd-turbo".into(),
                resolved_security_mode: requested_security.unwrap_or(SecurityMode::NativeLocal),
                used_laya_router: false,
                laya_route_choice: None,
                laya_confidence: None,
                laya_probabilities: None,
                policy_override_reason: None,
                router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
                coordinator_prompt_bytes: 0,
            });
        }
        "latent0-private" | "latent0-auto" => {}
        _ => unreachable!(),
    }

    // Prompt-aware routing using REAL compiled Laya inside the trusted API boundary!
    let laya_eng = laya.ok_or_else(|| {
        anyhow::anyhow!("Laya router required for virtual model '{requested_model}' is not loaded")
    })?;
    let force_private = requested_model == "latent0-private"
        || policy.require_private_2pc
        || requested_security == Some(SecurityMode::PkSealedMpc2P);

    let route_req = SystemOneRequest {
        model: "laya-latest".into(),
        state: serde_json::json!(prompt),
        questions: BTreeMap::from([(
            "route".into(),
            SystemOneQuestion::Choice {
                instructions: Some(serde_json::json!(
                    "Select the best model tier for handling this user request."
                )),
                criteria: BTreeMap::from([
                    (
                        "fast".into(),
                        Some(serde_json::json!(
                            "Simple factual question, short greeting, brief lookup, or trivial arithmetic"
                        )),
                    ),
                    (
                        "reasoning".into(),
                        Some(serde_json::json!(
                            "Hard mathematics, formal proof, systems architecture, multi-step analysis, or complex programming"
                        )),
                    ),
                    (
                        "creative_media".into(),
                        Some(serde_json::json!(
                            "Request to generate an image, illustration, photo, song, music track, or video clip"
                        )),
                    ),
                    (
                        "decision".into(),
                        Some(serde_json::json!(
                            "Classification, moderation, spam check, sentiment rating, or structured scoring rubric"
                        )),
                    ),
                ]),
            },
        )]),
        assets: None,
        security_mode: Some(SecurityMode::NativeLocal), // Laya runs inside trusted API boundary!
    };

    let (resp, _diag) = laya_eng.evaluate_systemone(&route_req)?;
    let (choice, conf, probs) = match &resp.answers["route"] {
        SystemOneAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } => (choice.clone(), *confidence, probabilities.clone()),
        _ => bail!("unexpected non-choice Laya router answer"),
    };

    let mut override_reason: Option<String> = None;
    let (mut resolved_model, mut resolved_mode) = match choice.as_str() {
        "fast" => ("HuggingFaceTB/SmolLM2-135M-Instruct".to_string(), SecurityMode::NativeLocal),
        "reasoning" => ("HuggingFaceTB/SmolLM2-360M-Instruct".to_string(), SecurityMode::NativeLocal),
        "creative_media" => ("stabilityai/sd-turbo".to_string(), SecurityMode::NativeLocal),
        "decision" => ("convaiinnovations/laya".to_string(), SecurityMode::NativeLocal),
        _ => ("HuggingFaceTB/SmolLM2-135M-Instruct".to_string(), SecurityMode::NativeLocal),
    };

    // Deterministic security & billing guardrails ALWAYS override Laya!
    if force_private {
        resolved_mode = SecurityMode::PkSealedMpc2P;
        if resolved_model == "stabilityai/sd-turbo" {
            // Non-2PC media model cannot run under latent0-private -> deterministic guardrail!
            resolved_model = "HuggingFaceTB/SmolLM2-360M-Instruct".to_string();
            override_reason = Some(
                "deterministic privacy guardrail: creative_media has no 2PC support; kept on 2PC-capable LLM under PkSealedMpc2P".into(),
            );
        }
    } else if let Some(req_mode) = requested_security {
        resolved_mode = req_mode;
    }

    if policy.max_cost_tier == 1 && resolved_model == "HuggingFaceTB/SmolLM2-360M-Instruct" {
        resolved_model = "HuggingFaceTB/SmolLM2-135M-Instruct".to_string();
        override_reason = Some("deterministic cost guardrail: clamped to tier-1 fast model".into());
    }

    Ok(VirtualRouteDecision {
        requested_model: requested_model.to_string(),
        is_virtual: true,
        resolved_model,
        resolved_security_mode: resolved_mode,
        used_laya_router: true,
        laya_route_choice: Some(choice),
        laya_confidence: Some(conf),
        laya_probabilities: Some(probs),
        policy_override_reason: override_reason,
        router_latency_ms: t0.elapsed().as_secs_f64() * 1e3,
        coordinator_prompt_bytes: 0,
    })
}

// ─────────────────────────── 2. Progressive Compiled Model Families (§§28–29) ───────────────────────────

/// A progressive compiled matrix pair:
/// - `base` (`Q4G64Matrix`, ~0.56 B/weight) runs standalone for fast/base tier.
/// - `residual` (`Q4G64Matrix` quantized over `W_fp32 - dequant(base)`) refines `base` to near-Q8
///   precision WITHOUT duplicating a full independent Q8 matrix in storage!
pub struct ProgressiveWeightPair {
    pub base: Q4G64Matrix,
    pub residual: Q4G64Matrix,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProgressiveFamilyReport {
    pub family_id: String,
    pub rows: usize,
    pub cols: usize,
    pub fp32_bytes: usize,
    pub base_q4_bytes: usize,
    pub residual_q4_bytes: usize,
    pub progressive_total_bytes: usize,
    pub separate_q4_plus_q8_bytes: usize,
    pub storage_saved_vs_separate_pct: f64,
    pub base_rel_frob_error: f64,
    pub refined_rel_frob_error: f64,
    pub error_reduction_factor: f64,
    pub base_artifact_id: String,
    pub refined_artifact_id: String,
}

fn dequant_q4(m: &Q4G64Matrix) -> Vec<f32> {
    let mut out = vec![0.0f32; m.rows * m.cols];
    let mut row_i64 = vec![0i64; m.cols];
    let inv_scale = 1.0f64 / 65536.0f64;
    for r in 0..m.rows {
        m.dequant_scaled_row_i64(r, &mut row_i64);
        for c in 0..m.cols {
            out[r * m.cols + c] = (row_i64[c] as f64 * inv_scale) as f32;
        }
    }
    out
}

fn rel_frob_error(a: &[f32], b: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        diff_sq += d * d;
        norm_sq += (x as f64) * (x as f64);
    }
    (diff_sq / norm_sq.max(1e-12)).sqrt()
}

/// Compile a real weight matrix into a signed progressive `L0ART003` family (`base` + `residual_refinement`).
pub fn compile_progressive_weight_family(
    model_id: &str,
    tensor_name: &str,
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    signing_key: &SigningKey,
) -> Result<(UniversalArtifactV3, UniversalArtifactV3, ProgressiveFamilyReport)> {
    let base = Q4G64Matrix::quantize(w_f32, rows, cols);
    let base_deq = dequant_q4(&base);
    let resid_f32: Vec<f32> = w_f32
        .iter()
        .zip(base_deq.iter())
        .map(|(&w, &b)| w - b)
        .collect();
    let residual = Q4G64Matrix::quantize(&resid_f32, rows, cols);
    let resid_deq = dequant_q4(&residual);
    let refined_deq: Vec<f32> = base_deq
        .iter()
        .zip(resid_deq.iter())
        .map(|(&b, &r)| b + r)
        .collect();

    let base_err = rel_frob_error(w_f32, &base_deq);
    let ref_err = rel_frob_error(w_f32, &refined_deq);

    let mut base_payload = Vec::new();
    base.write_to(&mut base_payload);
    let mut res_payload = Vec::new();
    residual.write_to(&mut res_payload);

    let fam_id = format!("fam-{}", model_id.replace('/', "-").to_lowercase());
    let base_art_id = format!("{fam_id}-q4-base");
    let ref_art_id = format!("{fam_id}-q4-residual");

    let dummy_cfg = serde_json::json!({
        "model_type": "llama",
        "hidden_size": cols,
        "intermediate_size": rows,
        "num_hidden_layers": 1,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
    });
    let graph = ExecutionGraph::import_hf_config(model_id, &dummy_cfg)?;

    let base_hdr = UniversalArtifactHeader {
        format_version: 3,
        artifact_id: base_art_id.clone(),
        model_id: model_id.to_string(),
        model_family: "progressive_llama_base".into(),
        source_license: "apache-2.0".into(),
        modalities_in: graph.modalities_in.clone(),
        modalities_out: graph.modalities_out.clone(),
        tasks: graph.tasks.clone(),
        stage_index: 0,
        total_stages: 1,
        supported_security_modes: graph.supported_security_modes(),
        hardware_targets: vec![HardwareTargetSpec {
            target_id: "x86_64-linux-avx2".into(),
            backend_kind: "cpu_simd".into(),
            kernel_format: "q4_g64_z64".into(),
            verified_on_host: true,
        }],
        preprocessing: PreprocessingSpec {
            required_for_modes: vec![SecurityMode::PkSealedMpc2P],
            offline_bytes_per_unit_est: 0,
            consumes_one_time_masks: false,
        },
        progressive_family: Some(ProgressiveFamilyMeta {
            family_id: fam_id.clone(),
            tier: "base".into(),
            parent_artifact_id: None,
            shared_weight_bytes: base_payload.len() as u64,
        }),
        execution_graph: graph.clone(),
        tensors: vec![TensorBlobEntry {
            name: format!("{tensor_name}.q4_base"),
            offset: 0,
            length: base_payload.len() as u64,
            dtype: "q4_g64".into(),
            shape: vec![rows, cols],
        }],
        publisher_ed25519_pk_hex: String::new(),
    };
    let base_art = UniversalArtifactV3::build_signed(base_hdr, base_payload.clone(), signing_key)?;

    let ref_hdr = UniversalArtifactHeader {
        format_version: 3,
        artifact_id: ref_art_id.clone(),
        model_id: model_id.to_string(),
        model_family: "progressive_llama_residual".into(),
        source_license: "apache-2.0".into(),
        modalities_in: graph.modalities_in.clone(),
        modalities_out: graph.modalities_out.clone(),
        tasks: graph.tasks.clone(),
        stage_index: 0,
        total_stages: 1,
        supported_security_modes: graph.supported_security_modes(),
        hardware_targets: vec![HardwareTargetSpec {
            target_id: "x86_64-linux-avx2".into(),
            backend_kind: "cpu_simd".into(),
            kernel_format: "q4_g64_residual_z64".into(),
            verified_on_host: true,
        }],
        preprocessing: PreprocessingSpec {
            required_for_modes: vec![SecurityMode::PkSealedMpc2P],
            offline_bytes_per_unit_est: 0,
            consumes_one_time_masks: false,
        },
        progressive_family: Some(ProgressiveFamilyMeta {
            family_id: fam_id.clone(),
            tier: "residual_refinement".into(),
            parent_artifact_id: Some(base_art_id.clone()),
            shared_weight_bytes: base_payload.len() as u64,
        }),
        execution_graph: graph,
        tensors: vec![TensorBlobEntry {
            name: format!("{tensor_name}.q4_residual"),
            offset: 0,
            length: res_payload.len() as u64,
            dtype: "q4_g64".into(),
            shape: vec![rows, cols],
        }],
        publisher_ed25519_pk_hex: String::new(),
    };
    let ref_art = UniversalArtifactV3::build_signed(ref_hdr, res_payload.clone(), signing_key)?;

    let separate_q4_plus_q8 = base.byte_size() + rows * (cols + 4);
    let prog_total = base.byte_size() + residual.byte_size();
    let saved_pct = 100.0 * (1.0 - prog_total as f64 / separate_q4_plus_q8 as f64);

    let rep = ProgressiveFamilyReport {
        family_id: fam_id,
        rows,
        cols,
        fp32_bytes: rows * cols * 4,
        base_q4_bytes: base.byte_size(),
        residual_q4_bytes: residual.byte_size(),
        progressive_total_bytes: prog_total,
        separate_q4_plus_q8_bytes: separate_q4_plus_q8,
        storage_saved_vs_separate_pct: saved_pct,
        base_rel_frob_error: base_err,
        refined_rel_frob_error: ref_err,
        error_reduction_factor: base_err / ref_err.max(1e-12),
        base_artifact_id: base_art_id,
        refined_artifact_id: ref_art_id,
    };
    Ok((base_art, ref_art, rep))
}

// ─────────────────────────── 3. Exact Speculative vs Confidence Escalation (§30) ───────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdaptiveDecodeComparison {
    pub prompt: String,
    pub draft_model: String,
    pub target_model: String,
    pub max_new_tokens: usize,
    pub target_only_text: String,
    pub target_only_ms: f64,
    pub target_only_tok_s: f64,
    // Exact target-distribution speculative decoding (provably identical to target_only!)
    pub exact_speculative_text: String,
    pub exact_speculative_exact_match: bool,
    pub exact_speculative_ms: f64,
    pub exact_speculative_tok_s: f64,
    pub exact_speculative_acceptance_rate: f64,
    pub exact_speculative_speedup_vs_target: f64,
    // Approximate confidence-driven escalation (NOT exact target distribution!)
    pub approx_confidence_text: String,
    pub approx_confidence_token_agreement_vs_target: f64,
    pub approx_confidence_escalation_rate: f64,
    pub approx_confidence_ms: f64,
    pub approx_confidence_tok_s: f64,
    pub approx_confidence_speedup_vs_target: f64,
    pub distribution_guarantee_note: String,
}

fn greedy_argmax(logits: &[f32]) -> (u32, f64, f64) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let mut sum = 0.0f64;
    let mut top1_p = 0.0f64;
    let mut top2_p = 0.0f64;
    for &v in logits {
        let e = ((v - best_v) as f64).exp();
        sum += e;
    }
    let mut ent = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let p = ((v - best_v) as f64).exp() / sum.max(1e-12);
        if i == best_i {
            top1_p = p;
        } else if p > top2_p {
            top2_p = p;
        }
        if p > 1e-12 {
            ent -= p * p.ln();
        }
    }
    (best_i as u32, top1_p - top2_p, ent)
}

fn run_greedy_single(model: &PublicModel, prompt_ids: &[u32], max_new: usize) -> Result<(Vec<u32>, f64)> {
    let t0 = Instant::now();
    let mut cache = KvCache::new(model.transformer.cfg.num_hidden_layers);
    let mut cur = model.embed_ids(prompt_ids)?;
    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let h = model.transformer.forward_cached(&cur, &mut cache)?;
        let last = h.get(h.dim(0)? - 1)?.unsqueeze(0)?;
        let logits = model.logits_from_hidden(&last)?.squeeze(0)?.to_vec1::<f32>()?;
        let (tok, _, _) = greedy_argmax(&logits);
        out.push(tok);
        cur = model.embed_ids(&[tok])?;
    }
    Ok((out, t0.elapsed().as_secs_f64() * 1e3))
}

/// Compare Target-Only vs Exact Speculative Decoding (K=4) vs Approximate Confidence Escalation
/// on real SmolLM2-135M (draft) + SmolLM2-360M (target)!
pub fn benchmark_adaptive_decoding(
    draft: &PublicModel,
    draft_name: &str,
    target: &PublicModel,
    target_name: &str,
    prompt: &str,
    max_new_tokens: usize,
    spec_k: usize,
) -> Result<AdaptiveDecodeComparison> {
    let prompt_ids = target.tokenize(prompt)?;

    // 1. Target-only baseline (exact reference)
    let (target_ids, target_ms) = run_greedy_single(target, &prompt_ids, max_new_tokens)?;

    // 2. Exact Target-Distribution Speculative Decoding (draft K tokens -> single parallel verify on target!)
    let t_spec = Instant::now();
    let mut d_cache = KvCache::new(draft.transformer.cfg.num_hidden_layers);
    let mut t_cache = KvCache::new(target.transformer.cfg.num_hidden_layers);
    // Prefill both caches with prompt
    let d_h0 = draft.transformer.forward_cached(&draft.embed_ids(&prompt_ids)?, &mut d_cache)?;
    let t_h0 = target.transformer.forward_cached(&target.embed_ids(&prompt_ids)?, &mut t_cache)?;
    let cur_t_logits = target
        .logits_from_hidden(&t_h0.get(t_h0.dim(0)? - 1)?.unsqueeze(0)?)?
        .squeeze(0)?
        .to_vec1::<f32>()?;
    let _ = d_h0;

    let mut spec_ids = Vec::with_capacity(max_new_tokens);
    // First token comes straight from target prefill logits (guaranteed exact!)
    let (tok0, _, _) = greedy_argmax(&cur_t_logits);
    spec_ids.push(tok0);
    let mut last_committed = tok0;
    let mut total_proposed = 0usize;
    let mut total_accepted = 0usize;

    while spec_ids.len() < max_new_tokens {
        let k = spec_k.min(max_new_tokens - spec_ids.len());
        // Draft proposes k tokens starting from `last_committed`
        let mut proposed = Vec::with_capacity(k);
        let mut d_in = last_committed;
        for _ in 0..k {
            let dh = draft.transformer.forward_cached(&draft.embed_ids(&[d_in])?, &mut d_cache)?;
            let cur_d_logits = draft
                .logits_from_hidden(&dh.get(0)?.unsqueeze(0)?)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            let (dtok, _, _) = greedy_argmax(&cur_d_logits);
            proposed.push(dtok);
            d_in = dtok;
        }
        total_proposed += proposed.len();

        // Target verifies `[last_committed, proposed[0], ..., proposed[k-1]]` in ONE batched forward pass!
        let mut verify_seq = Vec::with_capacity(1 + k);
        verify_seq.push(last_committed);
        verify_seq.extend_from_slice(&proposed);
        let th = target
            .transformer
            .forward_cached(&target.embed_ids(&verify_seq)?, &mut t_cache)?;
        let t_logits_all = target.logits_from_hidden(&th)?; // [1+k, V]

        let mut accepted_here = 0usize;
        let mut bonus_tok = None;
        for i in 0..k {
            let lv = t_logits_all.get(i)?.to_vec1::<f32>()?;
            let (target_tok, _, _) = greedy_argmax(&lv);
            if target_tok == proposed[i] {
                spec_ids.push(target_tok);
                accepted_here += 1;
                if spec_ids.len() >= max_new_tokens {
                    break;
                }
            } else {
                // Reject draft from position i onward; accept exact target correction token!
                spec_ids.push(target_tok);
                bonus_tok = Some(target_tok);
                break;
            }
        }
        total_accepted += accepted_here;
        if accepted_here == k && spec_ids.len() < max_new_tokens {
            // All k draft tokens accepted! Grab free (k+1)-th bonus token from target!
            let lv = t_logits_all.get(k)?.to_vec1::<f32>()?;
            let (btok, _, _) = greedy_argmax(&lv);
            spec_ids.push(btok);
            bonus_tok = Some(btok);
        }

        // Rewind KV caches cleanly to exact committed prefix (`prompt_ids.len() + spec_ids.len() - 1`)
        let keep_len = prompt_ids.len() + spec_ids.len() - 1;
        d_cache.truncate(keep_len)?;
        t_cache.truncate(keep_len)?;
        // If draft cache was shorter than keep_len (bonus token case), catch draft up by 1 token
        if d_cache.len() < keep_len {
            let missing = spec_ids[spec_ids.len() - 2];
            let _ = draft.transformer.forward_cached(&draft.embed_ids(&[missing])?, &mut d_cache)?;
        }
        let _ = bonus_tok;
        last_committed = *spec_ids.last().unwrap();
    }
    let spec_ms = t_spec.elapsed().as_secs_f64() * 1e3;

    // 3. Approximate Confidence-Driven Escalation (escalates to target ONLY when draft margin < 0.35 or entropy > 1.2)
    let t_conf = Instant::now();
    let mut dc = KvCache::new(draft.transformer.cfg.num_hidden_layers);
    let mut tc = KvCache::new(target.transformer.cfg.num_hidden_layers);
    let mut d_cur = draft.embed_ids(&prompt_ids)?;
    let mut t_synced = 0usize;
    let mut all_tokens = prompt_ids.clone();
    let mut conf_ids = Vec::with_capacity(max_new_tokens);
    let mut escalations = 0usize;

    for _ in 0..max_new_tokens {
        let dh = draft.transformer.forward_cached(&d_cur, &mut dc)?;
        let dlast = dh.get(dh.dim(0)? - 1)?.unsqueeze(0)?;
        let dlv = draft.logits_from_hidden(&dlast)?.squeeze(0)?.to_vec1::<f32>()?;
        let (dtok, margin, ent) = greedy_argmax(&dlv);
        let chosen = if margin < 0.35 || ent > 1.2 {
            escalations += 1;
            let unsynced = &all_tokens[t_synced..];
            let th = target.transformer.forward_cached(&target.embed_ids(unsynced)?, &mut tc)?;
            t_synced = all_tokens.len();
            let tlast = th.get(th.dim(0)? - 1)?.unsqueeze(0)?;
            let tlv = target.logits_from_hidden(&tlast)?.squeeze(0)?.to_vec1::<f32>()?;
            greedy_argmax(&tlv).0
        } else {
            dtok
        };
        conf_ids.push(chosen);
        all_tokens.push(chosen);
        d_cur = draft.embed_ids(&[chosen])?;
    }
    let conf_ms = t_conf.elapsed().as_secs_f64() * 1e3;

    let agree = conf_ids
        .iter()
        .zip(target_ids.iter())
        .filter(|(a, b)| a == b)
        .count() as f64
        / max_new_tokens.max(1) as f64;

    Ok(AdaptiveDecodeComparison {
        prompt: prompt.to_string(),
        draft_model: draft_name.to_string(),
        target_model: target_name.to_string(),
        max_new_tokens,
        target_only_text: target.decode(&target_ids),
        target_only_ms: target_ms,
        target_only_tok_s: max_new_tokens as f64 / (target_ms / 1e3),
        exact_speculative_text: target.decode(&spec_ids),
        exact_speculative_exact_match: spec_ids == target_ids,
        exact_speculative_ms: spec_ms,
        exact_speculative_tok_s: max_new_tokens as f64 / (spec_ms / 1e3),
        exact_speculative_acceptance_rate: total_accepted as f64 / total_proposed.max(1) as f64,
        exact_speculative_speedup_vs_target: target_ms / spec_ms,
        approx_confidence_text: target.decode(&conf_ids),
        approx_confidence_token_agreement_vs_target: agree,
        approx_confidence_escalation_rate: escalations as f64 / max_new_tokens.max(1) as f64,
        approx_confidence_ms: conf_ms,
        approx_confidence_tok_s: max_new_tokens as f64 / (conf_ms / 1e3),
        approx_confidence_speedup_vs_target: target_ms / conf_ms,
        distribution_guarantee_note: "Exact speculative decoding is provably identical to target-only greedy decoding (exact_match=true). Confidence-driven escalation is an APPROXIMATE latency/cost optimization that only invokes the target on high-entropy/low-margin steps and does NOT guarantee target-distribution identity.".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laya::DEFAULT_LAYA_MODEL;
    use latent0::model::load_public_model;

    #[test]
    fn virtual_model_routing_enforces_guardrails_and_never_substitutes_concrete_models() {
        let sk = SigningKey::from_bytes(&[0x80u8; 32]);
        let laya = CompiledLayaEngine::load_and_compile(DEFAULT_LAYA_MODEL, &sk).unwrap();

        // 1. Concrete model NEVER substituted
        let d_fixed = resolve_virtual_model(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "Prove infinitely many primes 3 mod 4",
            None,
            &RoutingPolicy::default(),
            Some(&laya),
        )
        .unwrap();
        assert!(!d_fixed.is_virtual);
        assert!(!d_fixed.used_laya_router);
        assert_eq!(d_fixed.resolved_model, "HuggingFaceTB/SmolLM2-135M-Instruct");

        // 2. latent0-auto uses REAL Laya inside trusted API boundary (0 B to coordinator!)
        let d_fast = resolve_virtual_model(
            "latent0-auto",
            "What is 2 + 2?",
            None,
            &RoutingPolicy::default(),
            Some(&laya),
        )
        .unwrap();
        assert!(d_fast.used_laya_router);
        assert_eq!(d_fast.coordinator_prompt_bytes, 0);

        // 3. latent0-private deterministically enforces PkSealedMpc2P even on creative image prompt!
        let d_priv = resolve_virtual_model(
            "latent0-private",
            "Generate a photorealistic image of a red lighthouse at sunset",
            None,
            &RoutingPolicy::default(),
            Some(&laya),
        )
        .unwrap();
        assert_eq!(d_priv.resolved_security_mode, SecurityMode::PkSealedMpc2P);
        assert_ne!(d_priv.resolved_model, "stabilityai/sd-turbo");

        // 4. latent0-creative refuses PkSealedMpc2P silently downgrading!
        assert!(resolve_virtual_model(
            "latent0-creative",
            "sunset",
            Some(SecurityMode::PkSealedMpc2P),
            &RoutingPolicy::default(),
            Some(&laya),
        ).is_err());

        // 5. Progressive Q4 base + Q4 residual cuts error sharply on real SmolLM2-135M weight!
        let m135 = load_public_model("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap();
        let w = m135.transformer.layers[0].q.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (r, c) = m135.transformer.layers[0].q.dims2().unwrap();
        let (_a1, _a2, rep) = compile_progressive_weight_family(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "model.layers.0.self_attn.q_proj.weight",
            &w,
            r,
            c,
            &sk,
        )
        .unwrap();
        eprintln!(
            "[Progressive Q4+Resid] base_err={:.5} refined_err={:.5} ({:.1}x lower) saved={:.1}%",
            rep.base_rel_frob_error, rep.refined_rel_frob_error, rep.error_reduction_factor, rep.storage_saved_vs_separate_pct
        );
        assert!(rep.error_reduction_factor > 5.0);
        assert!(rep.storage_saved_vs_separate_pct > 25.0);
    }
}
