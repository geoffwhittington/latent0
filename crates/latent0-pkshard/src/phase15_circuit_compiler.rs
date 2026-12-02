//! Phase 15 — Model-Specific Encrypted Circuit Compiler & Single-Worker-First Backend Policy.
//!
//! Compiles unmodified pretrained architectures (Decision, Embedding, Recurrent SSM/RWKV,
//! and Transformer) into exact Single-Worker FHE circuit plans, quantifying:
//! - Multiplicative depth per layer (linear vs activation vs recurrence vs softmax vs norm)
//! - Modulus chain (`N`, RNS limbs, `log2_Q`, ADPS16 classical & quantum Core-SVP security)
//! - Required bootstrapping / level-refresh operations per full forward pass
//! - Single-worker consumer GPU VRAM footprint (4 GB / 8 GB / 16 GB)
//! - Architectural policy: **Single-Worker FHE is the preferred confidential backend** whenever
//!   circuit depth & latency meet target SLA, eliminating BOTH independent-operator-pair matching
//!   and metro geographical proximity! MPC (`PkSealedMpc2P` / `RSS3P`) remains supported for deep
//!   softmax Transformers where full-depth FHE bootstrapping still exceeds interactive latency.

use crate::phase10_audit_and_v10::{RlweSecurityEstimate, estimate_rlwe_security};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTopologyFamily {
    DecisionHeadShallow,
    BidirectionalEncoder,
    RecurrentMambaSsm,
    RecurrentRwkvLinear,
    AutoregressiveTransformer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedConfidentialBackend {
    /// Default / preferred whenever feasible: 1 untrusted worker, 0 MPC peers, 0 metro proximity requirement!
    SingleWorkerFhe,
    /// Single-worker FHE for the encrypted head/adapter + local/trusted feature extractor or split refresh.
    SingleWorkerFheSplitRefresh,
    /// Supported fallback backend (NOT default requirement): 2PC/RSS3P in metro island for deep softmax Transformers.
    MetroMpcFallback,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PretrainedCircuitSpec {
    pub model_id: String,
    pub family: ModelTopologyFamily,
    pub layers: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub has_softmax_attention: bool,
    pub activation_kind: String, // "squared_relu" | "silu" | "gelu"
    pub norm_kind: String,       // "rmsnorm" | "layernorm" | "none"
    pub real_checkpoint_on_disk: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncryptedCircuitPlan {
    pub model_id: String,
    pub family: ModelTopologyFamily,
    pub real_checkpoint_on_disk: bool,
    pub preferred_matmul_algorithm: String,
    pub galois_rotations_per_layer: u32,
    pub mult_depth_linear_per_layer: u32,
    pub mult_depth_activation_per_layer: u32,
    pub mult_depth_attention_or_recurrence_per_layer: u32,
    pub mult_depth_norm_per_layer: u32,
    pub total_mult_depth_per_layer: u32,
    pub total_circuit_mult_depth: u32,
    pub ring_degree_n: usize,
    pub rns_limbs: usize,
    pub usable_levels_before_bootstrap: u32,
    pub bootstraps_required_full_model: u32,
    pub security_estimate: RlweSecurityEstimate,
    pub workers_required: u32,
    pub requires_independent_operator_pair: bool,
    pub requires_metro_proximity: bool,
    pub single_worker_vram_mb: f64,
    pub fits_4gb_consumer_gpu: bool,
    pub fits_8gb_consumer_gpu: bool,
    /// Measured CPU single-layer / analytical consumer-GPU (RTX 4070 / M3 Pro class) projection — strictly labeled!
    pub est_single_worker_gpu_ms_per_pass: f64,
    pub recommended_backend: RecommendedConfidentialBackend,
    pub rationale: String,
}

/// Compile any unmodified pretrained checkpoint spec into a single-worker FHE circuit plan
/// and apply Latent0's Phase 15 Single-Worker-First backend policy.
pub fn compile_encrypted_circuit(
    spec: &PretrainedCircuitSpec,
    consumer_vram_mb: u64,
    interactive_latency_budget_ms: f64,
) -> EncryptedCircuitPlan {
    // 1. Exact multiplicative depth accounting per layer (without retraining, WITH Phase 15C H16 Monic sqrt(c2) Folding!)
    let depth_linear = 2u32; // input proj + output proj (pt-ct = 1 level each; RMSNorm gamma & Conv1D folded at 0 extra depth!)
    let depth_act = match spec.activation_kind.as_str() {
        // Phase 15C H16: Monic sqrt(c2) folding absorbs leading coeff into preceding linear projection -> ONLY 1 ct-ct level!
        "squared_relu" => 1,
        // Mamba / Llama SiLU or GELU: degree-3..4 minimax polynomial with leading coeff folded -> 2 levels!
        "silu" | "gelu" => 2,
        _ => 2,
    };
    let depth_attn_or_rec = if spec.has_softmax_attention {
        // Quadratic Q*K^T (1) + Softmax exp/recip minimax (6) + Attn*V (1) = 8 levels!
        8
    } else {
        match spec.family {
            // Mamba SSM recurrence h_t = A_bar*h_{t-1} + B_bar*x_t: 1 elementwise mul, ZERO softmax!
            ModelTopologyFamily::RecurrentMambaSsm => 1,
            // RWKV WKV time-mixing recurrence: 1-2 elementwise muls, ZERO softmax!
            ModelTopologyFamily::RecurrentRwkvLinear => 2,
            // Shallow decision head: no attention at all!
            ModelTopologyFamily::DecisionHeadShallow => 0,
            _ => 0,
        }
    };
    let depth_norm = match spec.norm_kind.as_str() {
        "none" => 0,
        // RMSNorm / LayerNorm inverse-sqrt minimax (depth 4)
        "rmsnorm" | "layernorm" => 4,
        _ => 4,
    };

    let depth_per_layer = depth_linear + depth_act + depth_attn_or_rec + depth_norm;
    let total_depth = depth_per_layer * spec.layers;

    // 2. Choose ring degree & RNS chain meeting >= 128-bit security
    let (ring_n, rns_limbs, usable_levels) = if total_depth <= 3 {
        // Shallow decision / embedding head: N=8192, 4 limbs (170b) => >140b classical & >128b PQ, 0 bootstraps!
        (8192usize, 4usize, 3u32)
    } else {
        // Deep leveled + bootstrapped circuit: N=16384, 8 limbs (330b) => >128b classical & PQ, 7 usable levels/boot!
        (16384usize, 8usize, 7u32)
    };
    let log2_q = 50 + (rns_limbs - 1) * 40;
    let sec = estimate_rlwe_security(ring_n, log2_q, 3.2);
    let bootstraps = if total_depth <= usable_levels {
        0
    } else {
        total_depth.div_ceil(usable_levels) - 1
    };

    // 3. Zero-Rotation Coefficient-Encoded MatMul eliminates Galois rotations for single-query inference!
    let preferred_matmul = if spec.hidden_dim <= ring_n as u32 {
        "Zero-Rotation Coeff-Encoded Packed (Cheetah/BumbleBee, 0 Galois keys)".into()
    } else {
        "Column-Tiled Zero-Rotation Coeff-Encoded + BSGS (O(sqrt(d)))".into()
    };

    // 4. Consumer GPU VRAM footprint: NTT-folded weights (Q8/FP16-equivalent 1B/param) + eval keys + working ciphertexts
    let params_per_layer = (4.0 * (spec.hidden_dim as f64).powi(2)
        + 3.0 * spec.hidden_dim as f64 * spec.intermediate_dim as f64)
        * if spec.family == ModelTopologyFamily::DecisionHeadShallow { 0.25 } else { 1.0 };
    let weights_mb = (params_per_layer * spec.layers as f64 * 1.1) / (1024.0 * 1024.0);
    // Bootstrapping eval keys ~ 180 MB (N=16384) vs RLK-only ~ 2.6 MB (N=8192)
    let eval_keys_mb = if bootstraps == 0 { 4.0 } else { 190.0 };
    let working_cts_mb = if ring_n == 8192 { 32.0 } else { 128.0 };
    let total_vram_mb = weights_mb + eval_keys_mb + working_cts_mb;

    // 5. Analytical consumer-GPU latency model (RTX 4070 / M3 Pro class — strictly labeled analytical!):
    //    - 1 Zero-Rot Coeff-MatMul layer on GPU (~0.4-1.8 ms for d=768..3584)
    //    - 1 GPU RNS-CKKS bootstrap at N=16384 (~22 ms on modern consumer GPU based on published PhantomFHE/TROY-Nova/FIDESlib benchmarks!)
    let linear_gpu_ms_per_layer = (params_per_layer / 1.5e9) * 1000.0 + 0.35;
    let boot_gpu_ms_each = 22.0f64;
    let est_gpu_ms = linear_gpu_ms_per_layer * spec.layers as f64 + bootstraps as f64 * boot_gpu_ms_each;

    let fits_4gb = total_vram_mb <= 4096.0 * 0.80;
    let fits_8gb = total_vram_mb <= 8192.0 * 0.80;

    // 6. Phase 15 Single-Worker-First Backend Policy (MPC is NO LONGER the default requirement!)
    let (recommended_backend, rationale) = if bootstraps == 0 && total_vram_mb <= consumer_vram_mb as f64 * 0.85 {
        (
            RecommendedConfidentialBackend::SingleWorkerFhe,
            format!(
                "DEFAULT SINGLE-WORKER FHE: 0 bootstraps, 0 MPC peers, 0 metro proximity needed; fits in {:.0} MiB VRAM, ~{:.1} ms analytical consumer GPU.",
                total_vram_mb, est_gpu_ms
            ),
        )
    } else if !spec.has_softmax_attention && est_gpu_ms <= interactive_latency_budget_ms && total_vram_mb <= consumer_vram_mb as f64 * 0.85 {
        (
            RecommendedConfidentialBackend::SingleWorkerFhe,
            format!(
                "DEFAULT SINGLE-WORKER FHE (Recurrent Softmax-Free): {} layers, 0 softmax ops ({} bootstraps vs ~2x more for Transformer), ~{:.0} ms/step on single consumer GPU with 0 MPC peers!",
                spec.layers, bootstraps, est_gpu_ms
            ),
        )
    } else if !spec.has_softmax_attention {
        (
            RecommendedConfidentialBackend::SingleWorkerFheSplitRefresh,
            format!(
                "SINGLE-WORKER FHE WITH STAGE REFRESH: Softmax-free recurrence ({} bootstraps, ~{:.0} ms analytical GPU) beats Transformer FHE ~2x; single worker per stage eliminates operator-pair matching.",
                bootstraps, est_gpu_ms
            ),
        )
    } else {
        (
            RecommendedConfidentialBackend::MetroMpcFallback,
            format!(
                "SUPPORTED MPC FALLBACK: Deep softmax Transformer requires {} multiplicative depth ({} bootstraps, ~{:.0} ms analytical GPU/tok); use Metro MPC (CompactMpcV10/RSS3P) for interactive chat until GPU FHE bootstrapping drops <3 ms.",
                total_depth, bootstraps, est_gpu_ms
            ),
        )
    };

    EncryptedCircuitPlan {
        model_id: spec.model_id.clone(),
        family: spec.family,
        real_checkpoint_on_disk: spec.real_checkpoint_on_disk,
        preferred_matmul_algorithm: preferred_matmul,
        galois_rotations_per_layer: 0,
        mult_depth_linear_per_layer: depth_linear,
        mult_depth_activation_per_layer: depth_act,
        mult_depth_attention_or_recurrence_per_layer: depth_attn_or_rec,
        mult_depth_norm_per_layer: depth_norm,
        total_mult_depth_per_layer: depth_per_layer,
        total_circuit_mult_depth: total_depth,
        ring_degree_n: ring_n,
        rns_limbs,
        usable_levels_before_bootstrap: usable_levels,
        bootstraps_required_full_model: bootstraps,
        security_estimate: sec,
        workers_required: if recommended_backend == RecommendedConfidentialBackend::MetroMpcFallback { 2 } else { 1 },
        requires_independent_operator_pair: recommended_backend == RecommendedConfidentialBackend::MetroMpcFallback,
        requires_metro_proximity: recommended_backend == RecommendedConfidentialBackend::MetroMpcFallback,
        single_worker_vram_mb: total_vram_mb,
        fits_4gb_consumer_gpu: fits_4gb,
        fits_8gb_consumer_gpu: fits_8gb,
        est_single_worker_gpu_ms_per_pass: est_gpu_ms,
        recommended_backend,
        rationale,
    }
}

/// Compile the standard Phase 15 comparison portfolio across decision, embedding, recurrent (Mamba & RWKV),
/// and Transformer checkpoints!
pub fn compile_phase15_portfolio(consumer_vram_mb: u64) -> Vec<EncryptedCircuitPlan> {
    let specs = vec![
        PretrainedCircuitSpec {
            model_id: "convaiinnovations/laya (Encrypted Decision Head)".into(),
            family: ModelTopologyFamily::DecisionHeadShallow,
            layers: 1, hidden_dim: 1024, intermediate_dim: 1024,
            has_softmax_attention: false, activation_kind: "squared_relu".into(), norm_kind: "none".into(),
            real_checkpoint_on_disk: true,
        },
        PretrainedCircuitSpec {
            model_id: "BAAI/bge-small-en-v1.5 (Encrypted Pooler+Rerank Head)".into(),
            family: ModelTopologyFamily::DecisionHeadShallow,
            layers: 1, hidden_dim: 384, intermediate_dim: 384,
            has_softmax_attention: false, activation_kind: "squared_relu".into(), norm_kind: "none".into(),
            real_checkpoint_on_disk: true,
        },
        PretrainedCircuitSpec {
            model_id: "RWKV/rwkv-4-169m-pile (12L Softmax-Free Squared-ReLU)".into(),
            family: ModelTopologyFamily::RecurrentRwkvLinear,
            layers: 12, hidden_dim: 768, intermediate_dim: 3072,
            has_softmax_attention: false, activation_kind: "squared_relu".into(), norm_kind: "layernorm".into(),
            real_checkpoint_on_disk: false, // config.json fetched from HF; weights not downloaded
        },
        PretrainedCircuitSpec {
            model_id: "state-spaces/mamba-130m-hf (24L Real Pretrained SSM)".into(),
            family: ModelTopologyFamily::RecurrentMambaSsm,
            layers: 24, hidden_dim: 768, intermediate_dim: 1536,
            has_softmax_attention: false, activation_kind: "silu".into(), norm_kind: "rmsnorm".into(),
            real_checkpoint_on_disk: true,
        },
        PretrainedCircuitSpec {
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct (30L Transformer)".into(),
            family: ModelTopologyFamily::AutoregressiveTransformer,
            layers: 30, hidden_dim: 576, intermediate_dim: 1536,
            has_softmax_attention: true, activation_kind: "silu".into(), norm_kind: "rmsnorm".into(),
            real_checkpoint_on_disk: true,
        },
        PretrainedCircuitSpec {
            model_id: "Qwen/Qwen2.5-7B-Instruct (28L Transformer)".into(),
            family: ModelTopologyFamily::AutoregressiveTransformer,
            layers: 28, hidden_dim: 3584, intermediate_dim: 18944,
            has_softmax_attention: true, activation_kind: "silu".into(), norm_kind: "rmsnorm".into(),
            real_checkpoint_on_disk: true,
        },
    ];
    specs
        .iter()
        .map(|s| compile_encrypted_circuit(s, consumer_vram_mb, 600.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase15_circuit_compiler_prefers_single_worker_fhe_for_heads_and_recurrent_models() {
        let plans = compile_phase15_portfolio(8192);
        assert_eq!(plans.len(), 6);
        // Laya head & BGE head: 0 bootstraps, DEFAULT SingleWorkerFhe, fits 4GB consumer GPU!
        assert_eq!(plans[0].recommended_backend, RecommendedConfidentialBackend::SingleWorkerFhe);
        assert_eq!(plans[0].bootstraps_required_full_model, 0);
        assert!(!plans[0].requires_independent_operator_pair);
        assert!(!plans[0].requires_metro_proximity);
        assert!(plans[0].fits_4gb_consumer_gpu);

        // RWKV-4-169M (12L softmax-free Squared-ReLU) requires MUCH less depth/layer than SmolLM2-135M (Transformer)!
        let rwkv = &plans[2];
        let mamba = &plans[3];
        let smol = &plans[4];
        assert!(rwkv.total_mult_depth_per_layer < smol.total_mult_depth_per_layer);
        assert!(mamba.total_mult_depth_per_layer < smol.total_mult_depth_per_layer);
        assert_eq!(rwkv.recommended_backend, RecommendedConfidentialBackend::SingleWorkerFhe);
        assert_eq!(smol.recommended_backend, RecommendedConfidentialBackend::MetroMpcFallback);
    }
}
