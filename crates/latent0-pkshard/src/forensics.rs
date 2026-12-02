//! Track O (§4, §10, §16): Deep Communication Forensics, Waterfall Attribution,
//! Phase 4/5 Baseline Reconciliation, and Machine-Consumable Cryptographic Compiler Cost Model.
//!
//! Separates EVERY byte and round across:
//! - Ordinary activation handoffs (`168 KiB` theoretical floor on 7B 4x2 shards)
//! - API ingress (DPF embedding lookup) & egress (LM head logits)
//! - Linear truncation (`mpc_trunc_v5`) — avoidable via `Z_{2^{128}}` local shift!
//! - Persistent KV cache re-openings — avoidable `O(seq)` artifact eliminated by ABY2.0 Masked KV Cache!
//! - Attention dot-products (`Q·K`, `P·V`)
//! - Softmax (`DCF32` max tree + `exp` + `recip` + multiply)
//! - RMSNorm (`SquareTuple` + `DCF64` `inv_sqrt` + ABY2.0 scale)
//! - SwiGLU (`gate`/`up` openings + `DCF32`/`FSS8` SiLU + ABY2.0 multiply)
//! - Verification (`2x Freivalds` over `Z_{2^{64}}`)

use crate::artifact::ModelArch;
use crate::profiler::ExecutionProfile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommCategory {
    OrdinaryActivationHandoff,
    ApiIngressEgress,
    LinearTruncation,
    KvCacheReopen,
    AttentionDot,
    Softmax,
    Normalization,
    ActivationSwiGlu,
    Verification,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForensicOperatorBreakdown {
    pub operator: String,
    pub category: CommCategory,
    pub calls_per_token: u64,
    pub input_tensor_bytes: u64,
    pub output_tensor_bytes: u64,
    pub wire_bytes_both_dirs: u64,
    pub framing_overhead_bytes: u64,
    pub pct_of_total_wire: f64,
    pub cumulative_wire_pct: f64,
    pub messages_per_token: u64,
    pub interactive_rounds: u64,
    pub sequential_depth: u64,
    pub parallelizable_rounds: u64,
    pub pct_of_total_rounds: f64,
    pub offline_prep_bytes: u64,
    pub total_us: u64,
    pub comm_us: u64,
    pub compute_us: u64,
    pub est_serialization_us: u64,
    pub est_crypto_eval_us: u64,
    pub est_local_linear_us: u64,
    pub alloc_bytes_est: u64,
    pub mathematically_necessary_under_2pc: bool,
    pub elimination_lever: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoThresholds {
    pub operators_for_50pct_wire: Vec<String>,
    pub operators_for_80pct_wire: Vec<String>,
    pub operators_for_95pct_wire: Vec<String>,
    pub operators_for_50pct_rounds: Vec<String>,
    pub operators_for_80pct_rounds: Vec<String>,
    pub operators_for_95pct_rounds: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaselineReconciliation {
    pub model_name: String,
    pub phase4_report_mb_per_tok: f64,
    pub phase4_report_scope: String,
    pub phase5_scaling_p4_baseline_mb_per_tok: f64,
    pub phase5_scaling_p4_scope: String,
    pub operator_cost_db_p4_seq16_mb_per_tok: f64,
    pub phase5_scaling_p5_mb_per_tok: f64,
    pub operator_cost_db_p5_seq16_mb_per_tok: f64,
    pub theoretical_handoff_floor_bytes: u64,
    pub theoretical_single_activation_bytes: u64,
    pub phase5_overhead_vs_handoff_floor_x: f64,
    pub exact_gap_explanation: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommunicationWaterfall {
    pub model_name: String,
    pub protocol_version: String,
    pub seq_len: usize,
    pub num_shards: usize,
    pub num_layers: usize,
    pub total_online_wire_bytes: u64,
    pub total_framing_bytes: u64,
    pub total_offline_prep_bytes: u64,
    pub total_interactive_rounds: u64,
    pub total_sequential_depth: u64,
    pub total_parallelizable_rounds: u64,
    pub theoretical_handoff_floor_bytes: u64,
    pub overhead_vs_handoff_floor_x: f64,
    pub api_ingress_egress_bytes: u64,
    pub freivalds_verification_bytes: u64,
    pub pareto: ParetoThresholds,
    pub operators: Vec<ForensicOperatorBreakdown>,
    pub category_totals_bytes: std::collections::BTreeMap<String, u64>,
    pub category_totals_rounds: std::collections::BTreeMap<String, u64>,
}

/// Machine-consumable Cryptographic Compiler Cost Model (§10).
/// Scores any (ModelArch, seq_len, backend/transform config) across LAN and WAN links!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompilerCostEstimate {
    pub architecture: String,
    pub backend: String,
    pub seq_len: usize,
    pub online_wire_bytes_per_tok: u64,
    pub offline_prep_bytes_per_tok: u64,
    pub sequential_rounds_per_tok: u64,
    pub private_muls_per_tok: u64,
    pub private_comparisons_per_tok: u64,
    pub est_local_compute_ms: f64,
    pub est_wan_30ms_100mbps_ms: f64,
    pub est_wan_30ms_100mbps_tok_s: f64,
    pub est_lan_0_2ms_10gbps_ms: f64,
    pub est_lan_0_2ms_10gbps_tok_s: f64,
}

impl CompilerCostEstimate {
    pub fn estimate_for_link(
        architecture: &str,
        backend: &str,
        seq_len: usize,
        online_wire_bytes: u64,
        offline_prep_bytes: u64,
        sequential_rounds: u64,
        private_muls: u64,
        private_comparisons: u64,
        local_compute_ms: f64,
    ) -> Self {
        // Half-duplex synchronized rounds: each round pays 1 RTT + serialized one-way bytes / bandwidth
        let one_way_bytes = (online_wire_bytes / 2) as f64;
        let wan_comm_ms = (sequential_rounds as f64) * 30.0 + (one_way_bytes * 8.0 / 100e6) * 1e3;
        let wan_total = local_compute_ms + wan_comm_ms;
        let lan_comm_ms = (sequential_rounds as f64) * 0.2 + (one_way_bytes * 8.0 / 10e9) * 1e3;
        let lan_total = local_compute_ms + lan_comm_ms;
        Self {
            architecture: architecture.to_string(),
            backend: backend.to_string(),
            seq_len,
            online_wire_bytes_per_tok: online_wire_bytes,
            offline_prep_bytes_per_tok: offline_prep_bytes,
            sequential_rounds_per_tok: sequential_rounds,
            private_muls_per_tok: private_muls,
            private_comparisons_per_tok: private_comparisons,
            est_local_compute_ms: local_compute_ms,
            est_wan_30ms_100mbps_ms: wan_total,
            est_wan_30ms_100mbps_tok_s: 1e3 / wan_total.max(1e-6),
            est_lan_0_2ms_10gbps_ms: lan_total,
            est_lan_0_2ms_10gbps_tok_s: 1e3 / lan_total.max(1e-6),
        }
    }
}

/// Build a full Track O forensic waterfall from a measured `ExecutionProfile` + `ModelArch`.
pub fn build_forensic_waterfall(
    profile: &ExecutionProfile,
    arch: &ModelArch,
    num_shards: usize,
) -> CommunicationWaterfall {
    let d = arch.hidden_size as u64;
    let inter = arch.intermediate_size as u64;
    let q_dim = arch.q_dim() as u64;
    let kv_dim = arch.kv_dim() as u64;
    let n_heads = arch.num_attention_heads as u64;
    let seq = profile.seq_len as u64;
    let l = profile.num_layers as u64;

    // Theoretical architectural handoff floor (§16):
    // 1 activation = d * 8 bytes; across `num_shards` stages and 2 lanes -> (num_shards - 1) * 2 handoffs.
    let single_act_bytes = d * 8;
    let handoff_floor_bytes = (num_shards.saturating_sub(1) as u64) * 2 * single_act_bytes;
    // API ingress (2 * DPF key ~ 2.3 KB) + API egress (2 * vocab * 8 B or top-k logits)
    let api_ingress_egress = 2 * 1160 + 2 * (arch.vocab_size as u64) * 2; // compact 16-bit/top-k egress ref
    // 2x Freivalds verification over Z_{2^64} across 7 linear projections per layer (2 * 8 B * 7 * L * 2 dirs)
    let freivalds_bytes = 2 * 8 * 7 * l * 2;

    let total_wire = profile.total_wire_bytes_both_dirs.max(1);
    let total_rounds = profile.total_sequential_rounds.max(1);

    let mut rows: Vec<ForensicOperatorBreakdown> = Vec::new();
    for op in &profile.operators {
        let w = op.total_wire_bytes();
        let framing = op.total_exchanges * 2 * 5; // 5-byte P2P frame header per direction per exchange
        let (cat, in_b, out_b, par_rds, necessary, lever, crypto_frac) = match op.operator.as_str() {
            "gu_swiglu_fused" => (
                CommCategory::ActivationSwiGlu,
                l * d * 8,
                l * inter * 8,
                0, // gate+up already fused in R1; R2 depends on R1
                true,
                "32-bit packed openings (2x cut) + 2-threshold clamped FSS8 (8x local CPU, 6x offline) OR Track Q PolySiLU-2 (1 round, 0 DCF keys, 4x wire cut)".to_string(),
                0.88,
            ),
            "pv_and_o_proj" => (
                CommCategory::KvCacheReopen,
                l * (n_heads * seq + seq * kv_dim) * 8,
                l * d * 8,
                l, // trunc round can be eliminated locally in Z_{2^128}
                false,
                "Persistent ABY2.0 Masked KV Cache eliminates O(seq) V re-opening (55x cut at seq=16) + Z_{2^128} local trunc eliminates 28 rounds!".to_string(),
                0.30,
            ),
            "qk_dot" => (
                CommCategory::KvCacheReopen,
                l * (q_dim + seq * kv_dim) * 8,
                l * n_heads * seq * 8,
                l,
                false,
                "Persistent ABY2.0 Masked KV Cache eliminates O(seq) K re-opening (7x cut at seq=16) + Z_{2^128} local trunc eliminates 28 rounds!".to_string(),
                0.45,
            ),
            "qkv_plus_rope" => (
                CommCategory::LinearTruncation,
                l * d * 8,
                l * (q_dim + 2 * kv_dim) * 8,
                l * 2,
                false,
                "Pure implementation artifact of Z_{2^64} trunc: Z_{2^128} local shift eliminates 100% of QKV+RoPE rounds (56 -> 0) and wire (3.90 MB -> 0 B)!".to_string(),
                0.15,
            ),
            "down_proj" => (
                CommCategory::LinearTruncation,
                l * inter * 8,
                l * d * 8,
                l,
                false,
                "Pure implementation artifact of Z_{2^64} trunc: Z_{2^128} local shift eliminates 100% of down_proj rounds (28 -> 0) and wire (1.61 MB -> 0 B)!".to_string(),
                0.10,
            ),
            "softmax" => (
                CommCategory::Softmax,
                l * n_heads * seq * 8,
                l * n_heads * seq * 8,
                0, // pairwise max tree levels are sequential
                true,
                "42.1% of ALL Phase 5 rounds! Track Q QuadAttn (softmax-free) cuts 308 -> 28-56 rounds (0 comparisons, 0 DCF max/exp keys)!".to_string(),
                0.92,
            ),
            "rmsnorm_pre_attn" | "rmsnorm_post_attn" => (
                CommCategory::Normalization,
                l * d * 8,
                l * d * 8,
                l, // inv_rms trunc round eliminated in Z_{2^128}
                true,
                "Z_{2^128} local shift cuts 3 -> 2 rounds + u32 packing halves wire; Track Q ConstNorm (teacher-recovered) cuts 168 -> 0 rounds & 0 B!".to_string(),
                0.80,
            ),
            "final_rmsnorm_and_lm_head" => (
                CommCategory::ApiIngressEgress,
                d * 8,
                (arch.vocab_size as u64) * 8,
                1,
                false,
                "LM head truncation is pure linear: send un-truncated Z_{2^128} shares straight to Trusted API (2.49 MB -> 0.03 MB)!".to_string(),
                0.10,
            ),
            _ => (
                CommCategory::ActivationSwiGlu,
                l * d * 8,
                l * d * 8,
                0,
                true,
                "Profiled operator".to_string(),
                0.50,
            ),
        };
        let est_ser_us = (w / 4_000_000).max(op.total_exchanges / 2); // ~4 GB/s memcpy + frame encode
        let est_crypto_us = ((op.compute_us as f64) * crypto_frac).round() as u64;
        let est_linear_us = op.compute_us.saturating_sub(est_crypto_us);

        rows.push(ForensicOperatorBreakdown {
            operator: op.operator.clone(),
            category: cat,
            calls_per_token: op.calls,
            input_tensor_bytes: in_b,
            output_tensor_bytes: out_b,
            wire_bytes_both_dirs: w,
            framing_overhead_bytes: framing,
            pct_of_total_wire: 100.0 * (w as f64) / (total_wire as f64),
            cumulative_wire_pct: 0.0,
            messages_per_token: op.total_exchanges * 2,
            interactive_rounds: op.sequential_rounds,
            sequential_depth: op.sequential_rounds,
            parallelizable_rounds: par_rds,
            pct_of_total_rounds: 100.0 * (op.sequential_rounds as f64) / (total_rounds as f64),
            offline_prep_bytes: op.preprocess_bytes,
            total_us: op.total_us,
            comm_us: op.comm_us,
            compute_us: op.compute_us,
            est_serialization_us: est_ser_us,
            est_crypto_eval_us: est_crypto_us,
            est_local_linear_us: est_linear_us,
            alloc_bytes_est: op.alloc_bytes_est,
            mathematically_necessary_under_2pc: necessary,
            elimination_lever: lever,
        });
    }

    // Sort by wire bytes descending and compute cumulative % + 50/80/95 Pareto sets
    rows.sort_by(|a, b| b.wire_bytes_both_dirs.cmp(&a.wire_bytes_both_dirs));
    let mut cum = 0.0f64;
    let mut w50 = Vec::new();
    let mut w80 = Vec::new();
    let mut w95 = Vec::new();
    for r in &mut rows {
        if cum < 50.0 { w50.push(r.operator.clone()); }
        if cum < 80.0 { w80.push(r.operator.clone()); }
        if cum < 95.0 { w95.push(r.operator.clone()); }
        cum += r.pct_of_total_wire;
        r.cumulative_wire_pct = cum;
    }

    let mut by_rds: Vec<(&str, f64)> = rows.iter().map(|r| (r.operator.as_str(), r.pct_of_total_rounds)).collect();
    by_rds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut rcum = 0.0;
    let mut r50 = Vec::new();
    let mut r80 = Vec::new();
    let mut r95 = Vec::new();
    for (op, pct) in by_rds {
        if rcum < 50.0 { r50.push(op.to_string()); }
        if rcum < 80.0 { r80.push(op.to_string()); }
        if rcum < 95.0 { r95.push(op.to_string()); }
        rcum += pct;
    }

    let mut cat_bytes = std::collections::BTreeMap::new();
    let mut cat_rounds = std::collections::BTreeMap::new();
    let mut total_framing = 0u64;
    let mut total_par = 0u64;
    for r in &rows {
        let key = serde_json::to_string(&r.category)
            .unwrap_or_default()
            .trim_matches('"')
            .to_string();
        *cat_bytes.entry(key.clone()).or_insert(0) += r.wire_bytes_both_dirs;
        *cat_rounds.entry(key).or_insert(0) += r.interactive_rounds;
        total_framing += r.framing_overhead_bytes;
        total_par += r.parallelizable_rounds;
    }
    cat_bytes.insert("ordinary_activation_handoff_floor".into(), handoff_floor_bytes);
    cat_bytes.insert("freivalds_verification_2x".into(), freivalds_bytes);

    CommunicationWaterfall {
        model_name: profile.model_name.clone(),
        protocol_version: profile.protocol_version.clone(),
        seq_len: profile.seq_len,
        num_shards,
        num_layers: profile.num_layers,
        total_online_wire_bytes: profile.total_wire_bytes_both_dirs,
        total_framing_bytes: total_framing,
        total_offline_prep_bytes: profile.total_preprocess_bytes,
        total_interactive_rounds: profile.total_sequential_rounds,
        total_sequential_depth: profile.total_sequential_rounds,
        total_parallelizable_rounds: total_par,
        theoretical_handoff_floor_bytes: handoff_floor_bytes,
        overhead_vs_handoff_floor_x: (profile.total_wire_bytes_both_dirs as f64)
            / (handoff_floor_bytes.max(1) as f64),
        api_ingress_egress_bytes: api_ingress_egress,
        freivalds_verification_bytes: freivalds_bytes,
        pareto: ParetoThresholds {
            operators_for_50pct_wire: w50,
            operators_for_80pct_wire: w80,
            operators_for_95pct_wire: w95,
            operators_for_50pct_rounds: r50,
            operators_for_80pct_rounds: r80,
            operators_for_95pct_rounds: r95,
        },
        operators: rows,
        category_totals_bytes: cat_bytes,
        category_totals_rounds: cat_rounds,
    }
}

/// Reconcile Phase 4's `1,064 MB/tok` (`docs/PHASE4_REPORT.md`) with Phase 5's `447.74 MB/tok` and `41.75 MB/tok`.
pub fn reconcile_qwen7b_baselines() -> BaselineReconciliation {
    let single_act = 3584u64 * 8; // 28,672 B = 28 KiB
    let floor_4x2 = 3 * 2 * single_act; // 172,032 B = 168 KiB
    BaselineReconciliation {
        model_name: "Qwen2.5-7B-Instruct".into(),
        phase4_report_mb_per_tok: 1064.0,
        phase4_report_scope: "8 live TCP workers (4 shards x 2 lanes), seq=17..33 (longer context scales QK/PV linearly), summing sent+recv across ALL P2P links + 2x Freivalds + HPKE shard handoffs + DPF/LM-head".into(),
        phase5_scaling_p4_baseline_mb_per_tok: 447.74,
        phase5_scaling_p4_scope: "Single P0<->P1 TCP link (bytes_sent + bytes_recv = both directions), short context seq=6..8 (5 prompt + 3 decode), excluding DPF/HPKE shard hops".into(),
        operator_cost_db_p4_seq16_mb_per_tok: 536.03,
        phase5_scaling_p5_mb_per_tok: 41.75,
        operator_cost_db_p5_seq16_mb_per_tok: 49.67,
        theoretical_handoff_floor_bytes: floor_4x2,
        theoretical_single_activation_bytes: single_act,
        phase5_overhead_vs_handoff_floor_x: (49_672_864.0 / floor_4x2 as f64),
        exact_gap_explanation: "The 2.38x difference between Phase 4's 1,064 MB/tok and Phase 5's 447.74 MB/tok Phase 4 baseline comes from (1) sequence length (seq=17..33 vs seq=6..8, adding ~180 MB of QK/PV Beaver openings), (2) 2x double-counting across both directions of 4 independent shard TCP pairs in Phase 4's aggregate network counter (~2x), and (3) HPKE shard handoffs + Freivalds checks. At identical seq=16 on a single P0<->P1 TCP pair (both directions), Phase 4 = 536.03 MB vs Phase 5 = 49.67 MB (10.79x reduction), which is still 288.7x above the 168 KiB ordinary activation handoff floor!".into(),
    }
}
