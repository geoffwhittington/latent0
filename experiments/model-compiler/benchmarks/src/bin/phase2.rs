//! Phase 2 Autonomous Research & Discovery CLI (`phase2`).

use anyhow::Result;
use clap::{Parser, Subcommand};
use half::f16;
use model_compiler::basis::TransformedModel;
use model_compiler::exp_c_bitplane::BitplaneMatrix;
use model_compiler::exp_d_factor::LowRankQ4;
use model_compiler::format::ModelArchMeta;
use model_compiler::gptq::{
    BitplaneGrid, CalibBitplaneMatrix, CalibVq2x4Block, quantize_gptq_bitplane,
};
use model_compiler::quant_ext::{
    MatrixQ4Asym, MatrixQ8, quantize_q4_llamacpp, quantize_q4_mse,
};
use model_compiler::svdllm::compile_svdllm_q4;
use model_compiler::track_g::{analyze_kronecker, analyze_moe_subspaces};
use model_compiler::weights::{MatrixF32, MatrixQ4, SafetensorsModel, find_hf_snapshot};
use model_runtime::baselines::Q4Interleaved;
use model_runtime::calib_runner::{ModelHessians, collect_model_hessians};
use model_runtime::eval::{AuditOp, RefEvalCache, evaluate_model_quality};
use model_runtime::exec_d::LowRankRuntime;
use model_runtime::exec_e::CompiledMatrix;
use model_runtime::fast_kernels::{FastOp, PreparedAct};
use model_runtime::fast_llm::{DecodeWorkspace, FastLayer, FastLlamaModel, precompute_rope};
use model_runtime::llm::{KvCache, Layer, LinearOp, LlamaModel, load_fp32_smollm2};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(name = "phase2", about = "Latent0 Phase 2 Autonomous Model Compiler Research")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// §17 Baseline Quality Audit: isolate exact cause of Q4 PPL gap & Uniform vs SuperoptExact diff
    Audit {
        #[arg(long, default_value = "results/p2_audit.json")]
        out: PathBuf,
    },
    /// Tracks D & E: 1T/2T/4T/8T scaling sweep, zero-alloc workspace, shared-input LUT fusion, loop-interchanged bitplane kernels
    TrackDMt {
        #[arg(long, default_value = "results/p2_track_d_mt.json")]
        out: PathBuf,
    },
    /// Tracks B & A: QuaRot Hadamard + AWQ basis transforms, Cholesky-Hessian GPTQ (4/3/2-bit balanced bitplanes),
    /// Sparse outlier corrections (1%/2%), and Hessian-calibrated SIMD 2x4 VQ!
    TrackBA {
        #[arg(long, default_value = "results/p2_track_b_a.json")]
        out: PathBuf,
    },
    /// Tracks C, A(V-GPTQ), B(Tied-QuaRot) & SVD-LLM: Per-tensor sensitivity profiling (210 tensors) +
    /// Knapsack/Greedy Pareto mixed-precision compiler across BP4/BP3/BP2/V-GPTQ/SVD-LLM!
    TrackCMixed {
        #[arg(long, default_value = "results/p2_track_c_mixed.json")]
        out: PathBuf,
        #[arg(long, default_value = "results/p2_sensitivity.json")]
        sens_out: PathBuf,
    },
    /// Track C (Staircase): Convex Staircase Mixed-Precision Allocator (`b4↔b3` in [3.5,4.5], `b3↔b2` in [2.5,3.5])
    /// reading saved `results/p2_sensitivity_fisher.json` (eliminates premature 4->2 jumps!)
    TrackCStaircase {
        #[arg(long, default_value = "results/p2_sensitivity_fisher.json")]
        sens_in: PathBuf,
        #[arg(long, default_value = "results/p2_track_c_staircase.json")]
        out: PathBuf,
    },
    /// Track G: Unconventional math — Van Loan Kronecker decomposition, L1i-safe tiny compiled operator
    /// + residual, and Granite-3.1-1B-MoE 32-expert subspace & 8-active-expert shared-LUT dispatch!
    TrackGUnconv {
        #[arg(long, default_value = "results/p2_track_g.json")]
        out: PathBuf,
    },
    /// §16 Scaling Validation: SmolLM2-360M-Instruct & Qwen2.5-1.5B-Instruct (DRAM-bandwidth regime >> 8 MiB L3!)
    TrackScale {
        #[arg(long, default_value = "results/p2_scaling.json")]
        out: PathBuf,
    },
}

#[derive(Clone, Copy)]
enum AuditScheme {
    Phase1Q4Q8Act,       // Exact Phase 1: amax/7.0, Q4 embed+lm_head, Q8_0 act
    Phase1Q4F32Act,      // Same Q4 weights, exact FP32 activations (isolates Q8_0 act error!)
    Phase1Bp4Exact,      // Same Q4 weights, bp4_avx2_i16_exact (isolates 15.562 vs 15.491!)
    LlamaCppQ4All,       // llama.cpp signed scale max/-8.0, all Q4
    Q4MseAll,            // MSE-optimal Q4_0 scale (4.50 bpw), all Q4
    Q4AsymAll,           // Asymmetric Q4_1 (5.00 bpw), all Q4_1
    Phase1Q4WithQ8Embed, // Phase 1 Q4 layers + Q8_0 embed_tokens/lm_head (isolates embed/head!)
    Q4MseWithQ8Embed,    // MSE-optimal Q4_0 layers + Q8_0 embed_tokens/lm_head
    Q4AsymWithQ8Embed,   // Asymmetric Q4_1 layers + Q8_0 embed_tokens/lm_head
    Q8All,               // Full Q8_0 model (sanity check near-FP32!)
}

fn build_audit_model(st: &SafetensorsModel, arch: &ModelArchMeta, tok: Tokenizer, scheme: AuditScheme) -> Result<(LlamaModel, usize)> {
    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let final_norm = st.load_vec_1d("model.norm.weight")?;

    let mut total_bytes = final_norm.len() * 4;

    let (embed_f16, lm_head, head_bytes) = match scheme {
        AuditScheme::Phase1Q4Q8Act => {
            let q4 = MatrixQ4::quantize_f32(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let q4i = Q4Interleaved::from_q4(&q4);
            let b = q4i.bytes();
            (dq, AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
        }
        AuditScheme::Phase1Q4F32Act => {
            let q4 = MatrixQ4::quantize_f32(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let q4i = Q4Interleaved::from_q4(&q4);
            let b = q4i.bytes();
            (dq, AuditOp::Q4F32Act(q4i).into_linear_op(), b)
        }
        AuditScheme::Phase1Bp4Exact => {
            let q4 = MatrixQ4::quantize_f32(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let bp = BitplaneMatrix::compile_exact_q4(&q4);
            let b = bp.total_bytes();
            (dq, LinearOp::Compiled(CompiledMatrix::Bitplane4Exact(bp)), b)
        }
        AuditScheme::LlamaCppQ4All => {
            let q4 = quantize_q4_llamacpp(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let q4i = Q4Interleaved::from_q4(&q4);
            let b = q4i.bytes();
            (dq, AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
        }
        AuditScheme::Q4MseAll => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let q4i = Q4Interleaved::from_q4(&q4);
            let b = q4i.bytes();
            (dq, AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
        }
        AuditScheme::Q4AsymAll => {
            let q4a = MatrixQ4Asym::quantize_f32(&embed_m);
            // Dequantize embed_tokens via Q4_1
            let mut dq = vec![f16::ZERO; embed_m.rows * embed_m.cols];
            for r in 0..q4a.rows {
                for b in 0..q4a.n_blocks {
                    let off = (r * q4a.n_blocks + b) * 20;
                    let d = f16::from_le_bytes([q4a.data[off], q4a.data[off + 1]]).to_f32();
                    let mv = f16::from_le_bytes([q4a.data[off + 2], q4a.data[off + 3]]).to_f32();
                    for j in 0..16 {
                        let byte = q4a.data[off + 4 + j];
                        let lo = (byte & 0x0F) as f32 * d + mv;
                        let hi = (byte >> 4) as f32 * d + mv;
                        let c0 = b * 32 + j;
                        if c0 < q4a.cols { dq[r * q4a.cols + c0] = f16::from_f32(lo); }
                        if c0 + 16 < q4a.cols { dq[r * q4a.cols + c0 + 16] = f16::from_f32(hi); }
                    }
                }
            }
            let b = q4a.bytes();
            (dq, AuditOp::Q4Asym(q4a).into_linear_op(), b)
        }
        AuditScheme::Phase1Q4WithQ8Embed
        | AuditScheme::Q4MseWithQ8Embed
        | AuditScheme::Q4AsymWithQ8Embed
        | AuditScheme::Q8All => {
            let q8 = MatrixQ8::quantize_f32(&embed_m);
            let dq = q8.dequantize_to_f16();
            let b = q8.bytes();
            (dq, AuditOp::Q8(q8).into_linear_op(), b)
        }
    };
    total_bytes += head_bytes;

    let conv = |name: &str| -> Result<(LinearOp, usize)> {
        let m = st.load_matrix_2d(name)?;
        let (op, b) = match scheme {
            AuditScheme::Phase1Q4Q8Act | AuditScheme::Phase1Q4WithQ8Embed => {
                let q4 = MatrixQ4::quantize_f32(&m);
                let q4i = Q4Interleaved::from_q4(&q4);
                let b = q4i.bytes();
                (AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
            }
            AuditScheme::Phase1Q4F32Act => {
                let q4 = MatrixQ4::quantize_f32(&m);
                let q4i = Q4Interleaved::from_q4(&q4);
                let b = q4i.bytes();
                (AuditOp::Q4F32Act(q4i).into_linear_op(), b)
            }
            AuditScheme::Phase1Bp4Exact => {
                let q4 = MatrixQ4::quantize_f32(&m);
                let bp = BitplaneMatrix::compile_exact_q4(&q4);
                let b = bp.total_bytes();
                (LinearOp::Compiled(CompiledMatrix::Bitplane4Exact(bp)), b)
            }
            AuditScheme::LlamaCppQ4All => {
                let q4 = quantize_q4_llamacpp(&m);
                let q4i = Q4Interleaved::from_q4(&q4);
                let b = q4i.bytes();
                (AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
            }
            AuditScheme::Q4MseAll | AuditScheme::Q4MseWithQ8Embed => {
                let q4 = quantize_q4_mse(&m);
                let q4i = Q4Interleaved::from_q4(&q4);
                let b = q4i.bytes();
                (AuditOp::Q4Q8Act(q4i).into_linear_op(), b)
            }
            AuditScheme::Q4AsymAll | AuditScheme::Q4AsymWithQ8Embed => {
                let q4a = MatrixQ4Asym::quantize_f32(&m);
                let b = q4a.bytes();
                (AuditOp::Q4Asym(q4a).into_linear_op(), b)
            }
            AuditScheme::Q8All => {
                let q8 = MatrixQ8::quantize_f32(&m);
                let b = q8.bytes();
                (AuditOp::Q8(q8).into_linear_op(), b)
            }
        };
        Ok((op, b))
    };

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        let in_n = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let po_n = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        total_bytes += (in_n.len() + po_n.len()) * 4;
        let (q_proj, bq) = conv(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let (k_proj, bk) = conv(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
        let (v_proj, bv) = conv(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
        let (o_proj, bo) = conv(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
        let (gate_proj, bg) = conv(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let (up_proj, bu) = conv(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let (down_proj, bd) = conv(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
        total_bytes += bq + bk + bv + bo + bg + bu + bd;
        layers.push(Layer {
            input_norm: in_n,
            post_norm: po_n,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    Ok((
        LlamaModel {
            arch: arch.clone(),
            embed_f16,
            layers,
            final_norm,
            lm_head,
            tokenizer: tok,
            multithreaded: true,
        },
        total_bytes,
    ))
}

fn run_audit(out: PathBuf) -> Result<()> {
    println!("=== Phase 2 §17 Baseline Quality Audit (SmolLM2-135M, 4 Held-Out Passages + 5 Probes) ===");
    let fp32 = load_fp32_smollm2(true)?;
    let arch = fp32.arch.clone();
    let ref_cache = RefEvalCache::build(&fp32)?;
    let fp32_rep = evaluate_model_quality("fp32_reference", &fp32, &ref_cache, true)?;
    println!(
        "FP32 Reference ({} held-out tokens): PPL={:.3} | Probes={}/{}",
        ref_cache.total_tokens, fp32_rep.heldout_ppl, fp32_rep.probes_passed, fp32_rep.probes_total
    );
    for pr in &fp32_rep.probes {
        println!("  [{}] {}: {}", if pr.passed { "PASS" } else { "FAIL" }, pr.name, pr.output);
    }
    drop(fp32);

    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;

    let schemes = [
        ("p1_q4_0_q8act", AuditScheme::Phase1Q4Q8Act),
        ("p1_q4_0_f32act", AuditScheme::Phase1Q4F32Act),
        ("p1_bp4_i16_exact", AuditScheme::Phase1Bp4Exact),
        ("llamacpp_q4_0_all", AuditScheme::LlamaCppQ4All),
        ("q4_0_mse_all", AuditScheme::Q4MseAll),
        ("q4_1_asym_all", AuditScheme::Q4AsymAll),
        ("p1_q4_0_q8embed", AuditScheme::Phase1Q4WithQ8Embed),
        ("q4_0_mse_q8embed", AuditScheme::Q4MseWithQ8Embed),
        ("q4_1_asym_q8embed", AuditScheme::Q4AsymWithQ8Embed),
        ("q8_0_all", AuditScheme::Q8All),
    ];

    let mut reports = vec![serde_json::json!({
        "label": "fp32_reference",
        "weight_mib": 256.6,
        "eff_bpw": 16.0,
        "report": fp32_rep,
    })];

    println!(
        "\n{:<20} {:>8} {:>6} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7}",
        "Scheme", "SizeMiB", "BPW", "PPL", "dPPL", "KL_Div", "Top1%", "Top5%", "Probes"
    );
    println!("{}", "-".repeat(92));

    let total_params = 134_515_008.0f64;

    // Also inspect exact token-0 logit max-diff between p1_q4_0_q8act and p1_bp4_i16_exact!
    let mut logits_q4: Option<Vec<f32>> = None;
    let mut logits_bp4: Option<Vec<f32>> = None;

    for (label, scheme) in schemes {
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (model, bytes) = build_audit_model(&st, &arch, tok, scheme)?;

        if matches!(scheme, AuditScheme::Phase1Q4Q8Act | AuditScheme::Phase1Bp4Exact) {
            let mut kv = model_runtime::llm::KvCache::new(&arch);
            let lg = model.forward_token(ref_cache.passages[0].1[0], 0, &mut kv, None);
            if matches!(scheme, AuditScheme::Phase1Q4Q8Act) {
                logits_q4 = Some(lg);
            } else {
                logits_bp4 = Some(lg);
            }
        }

        let rep = evaluate_model_quality(label, &model, &ref_cache, true)?;
        let mib = bytes as f64 / 1048576.0;
        let bpw = (bytes * 8) as f64 / total_params;
        println!(
            "{:<20} {:>7.2}M {:>6.2} {:>8.3} {:>+8.3} {:>8.4} {:>6.1}% {:>6.1}% {:>3}/{}",
            label,
            mib,
            bpw,
            rep.heldout_ppl,
            rep.ppl_delta_vs_fp32,
            rep.mean_kl_div,
            rep.top1_agree_pct,
            rep.top5_agree_pct,
            rep.probes_passed,
            rep.probes_total
        );
        reports.push(serde_json::json!({
            "label": label,
            "weight_bytes": bytes,
            "weight_mib": mib,
            "eff_bpw": bpw,
            "report": rep,
        }));
    }

    if let (Some(a), Some(b)) = (logits_q4, logits_bp4) {
        let err = model_compiler::weights::compute_error(&a, &b);
        println!(
            "\n=== Token-0 Logit Audit: p1_q4_0_q8act vs p1_bp4_i16_exact ===\n  rel_l2={:.8} max_abs={:.8} cosine={:.10}",
            err.rel_l2, err.max_abs_err, err.cosine_sim
        );
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&reports)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

#[derive(Clone, Copy)]
enum FastMode {
    Q4MseAll,
    Bp4ExactHybrid,
    Bp4TmacHybrid,
    Bp4ExactHybridQ8Head,
    Bp4TmacHybridQ8Head,
}

fn build_fast_smollm2(st: &SafetensorsModel, arch: &ModelArchMeta, tok: Tokenizer, mode: FastMode) -> Result<FastLlamaModel> {
    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let mut total_bytes = final_norm.len() * 4;

    let (embed_f16, lm_head) = match mode {
        FastMode::Q4MseAll => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let op = FastOp::Q4(Q4Interleaved::from_q4(&q4));
            total_bytes += op.bytes();
            (dq, op)
        }
        FastMode::Bp4ExactHybrid => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let op = FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&q4));
            total_bytes += op.bytes();
            (dq, op)
        }
        FastMode::Bp4TmacHybrid => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let op = FastOp::BpTmac(BitplaneMatrix::compile_exact_q4(&q4));
            total_bytes += op.bytes();
            (dq, op)
        }
        FastMode::Bp4ExactHybridQ8Head | FastMode::Bp4TmacHybridQ8Head => {
            let q8 = MatrixQ8::quantize_f32(&embed_m);
            let dq = q8.dequantize_to_f16();
            let op = FastOp::Q8(q8);
            total_bytes += op.bytes();
            (dq, op)
        }
    };

    let make_op = |name: &str, tall: bool| -> Result<FastOp> {
        let m = st.load_matrix_2d(name)?;
        let q4 = quantize_q4_mse(&m);
        Ok(match mode {
            FastMode::Q4MseAll => FastOp::Q4(Q4Interleaved::from_q4(&q4)),
            FastMode::Bp4ExactHybrid | FastMode::Bp4ExactHybridQ8Head => {
                if tall || (m.rows >= 576 && m.cols <= 576) {
                    FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&q4))
                } else {
                    FastOp::Q4(Q4Interleaved::from_q4(&q4))
                }
            }
            FastMode::Bp4TmacHybrid | FastMode::Bp4TmacHybridQ8Head => {
                if tall || (m.rows >= 576 && m.cols <= 576) {
                    FastOp::BpTmac(BitplaneMatrix::compile_exact_q4(&q4))
                } else {
                    FastOp::Q4(Q4Interleaved::from_q4(&q4))
                }
            }
        })
    };

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        let in_n = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let po_n = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        total_bytes += (in_n.len() + po_n.len()) * 4;
        let q_proj = make_op(&format!("model.layers.{l}.self_attn.q_proj.weight"), false)?;
        let k_proj = make_op(&format!("model.layers.{l}.self_attn.k_proj.weight"), false)?;
        let v_proj = make_op(&format!("model.layers.{l}.self_attn.v_proj.weight"), false)?;
        let o_proj = make_op(&format!("model.layers.{l}.self_attn.o_proj.weight"), false)?;
        let gate_proj = make_op(&format!("model.layers.{l}.mlp.gate_proj.weight"), true)?;
        let up_proj = make_op(&format!("model.layers.{l}.mlp.up_proj.weight"), true)?;
        let down_proj = make_op(&format!("model.layers.{l}.mlp.down_proj.weight"), false)?;
        total_bytes += q_proj.bytes() + k_proj.bytes() + v_proj.bytes() + o_proj.bytes()
            + gate_proj.bytes() + up_proj.bytes() + down_proj.bytes();
        layers.push(FastLayer {
            input_norm: in_n,
            post_norm: po_n,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            down_online_hadamard: false,
            down_hadamard_signs: None,
        });
    }
    let max_rope_pos = 1024;
    let (rope_cos, rope_sin) = precompute_rope(arch, max_rope_pos);
    Ok(FastLlamaModel {
        arch: arch.clone(),
        embed_f16,
        layers,
        final_norm,
        lm_head,
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos,
        total_weight_bytes: total_bytes,
        residual_rot: None,
    })
}

fn run_track_d_mt(out: PathBuf) -> Result<()> {
    println!("=== Phase 2 Tracks D & E: Thread Scaling (1/2/4/8T) + Shared-Input LUT Fusion + Loop Interchange ===");
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let fp32 = load_fp32_smollm2(true)?;
    let arch = fp32.arch.clone();
    let ref_cache = RefEvalCache::build(&fp32)?;
    drop(fp32);

    let prompt = "Explain how photosynthesis works in two clear sentences:";
    let max_gen = 48usize;
    let modes = [
        ("q4_mse_fused", FastMode::Q4MseAll),
        ("bp4_exact_fused", FastMode::Bp4ExactHybrid),
        ("bp4_tmac_fused", FastMode::Bp4TmacHybrid),
        ("bp4_exact_fused_q8head", FastMode::Bp4ExactHybridQ8Head),
        ("bp4_tmac_fused_q8head", FastMode::Bp4TmacHybridQ8Head),
    ];

    let mut rows = Vec::new();
    println!(
        "{:<24} {:>7} {:>3} {:>8} {:>9} {:>9} {:>8} {:>7}",
        "Config", "SizeMiB", "T", "TTFT(ms)", "Prefill", "Decode", "PPL", "KL_Div"
    );
    println!("{}", "-".repeat(86));

    for (label, mode) in modes {
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let model = build_fast_smollm2(&st, &arch, tok, mode)?;
        let qrep = model.eval_quality(label, &ref_cache, 4, false)?;
        let mib = model.total_weight_bytes as f64 / 1048576.0;

        for &threads in &[1usize, 2, 4, 8] {
            // Warmup 1 short run then median of 3 full runs for rock-solid timing!
            let _ = model.generate_with_threads(prompt, 8, threads)?;
            let mut decs = Vec::new();
            let mut prefs = Vec::new();
            let mut ttfts = Vec::new();
            for _ in 0..3 {
                let (_, _, ttft, prefill, decode) = model.generate_with_threads(prompt, max_gen, threads)?;
                ttfts.push(ttft);
                prefs.push(prefill);
                decs.push(decode);
            }
            ttfts.sort_by(|a, b| a.total_cmp(b));
            prefs.sort_by(|a, b| a.total_cmp(b));
            decs.sort_by(|a, b| a.total_cmp(b));
            let (ttft, prefill, decode) = (ttfts[1], prefs[1], decs[1]);

            println!(
                "{:<24} {:>6.2}M {:>3} {:>8.1} {:>7.1}t/s {:>7.1}t/s {:>8.3} {:>7.4}",
                label, mib, threads, ttft, prefill, decode, qrep.heldout_ppl, qrep.mean_kl_div
            );
            rows.push(serde_json::json!({
                "label": label,
                "threads": threads,
                "weight_bytes": model.total_weight_bytes,
                "weight_mib": mib,
                "ttft_ms": ttft,
                "prefill_tok_s": prefill,
                "decode_tok_s": decode,
                "heldout_ppl": qrep.heldout_ppl,
                "mean_kl_div": qrep.mean_kl_div,
                "top1_agree_pct": qrep.top1_agree_pct,
            }));
        }
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&rows)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

struct PrecomputedU {
    attn_u: Vec<Vec<f64>>,
    o_u: Vec<Vec<f64>>,
    mlp_u: Vec<Vec<f64>>,
    down_u: Vec<Vec<f64>>,
    attn_d: Vec<Vec<f64>>,
    o_d: Vec<Vec<f64>>,
    mlp_d: Vec<Vec<f64>>,
    down_d: Vec<Vec<f64>>,
}

impl PrecomputedU {
    fn from_hessians(h: &ModelHessians, damp: f64) -> Self {
        use rayon::prelude::*;
        let nl = h.attn_in.len();
        Self {
            attn_u: (0..nl).into_par_iter().map(|l| h.attn_in[l].cholesky_hinv(damp)).collect(),
            o_u: (0..nl).into_par_iter().map(|l| h.o_in[l].cholesky_hinv(damp)).collect(),
            mlp_u: (0..nl).into_par_iter().map(|l| h.mlp_in[l].cholesky_hinv(damp)).collect(),
            down_u: (0..nl).into_par_iter().map(|l| h.down_in[l].cholesky_hinv(damp)).collect(),
            attn_d: (0..nl).map(|l| h.attn_in[l].diag_h()).collect(),
            o_d: (0..nl).map(|l| h.o_in[l].diag_h()).collect(),
            mlp_d: (0..nl).map(|l| h.mlp_in[l].diag_h()).collect(),
            down_d: (0..nl).map(|l| h.down_in[l].diag_h()).collect(),
        }
    }
}

#[derive(Clone, Copy)]
enum QuantSpec {
    Fp32Verify,
    Bitplane {
        bits: usize,
        grid: BitplaneGrid,
        use_gptq: bool,
        sparse_frac: f64,
        q8_head: bool,
    },
    CalibVq2x4 {
        q8_head: bool,
    },
    CalibVq2x4Vgptq {
        q8_head: bool,
    },
}

fn compile_transformed_model(
    tm: &TransformedModel,
    arch: &ModelArchMeta,
    tok: Tokenizer,
    pu: Option<&PrecomputedU>,
    spec: QuantSpec,
) -> Result<FastLlamaModel> {
    let mut total_bytes = tm.final_norm.len() * 4;

    let (embed_f16, lm_head) = match spec {
        QuantSpec::Fp32Verify => {
            let emb: Vec<f16> = tm.embed_tokens.data.iter().map(|&v| f16::from_f32(v)).collect();
            let head_m = tm.lm_head.clone();
            total_bytes += head_m.data.len() * 2;
            let op = FastOp::Custom(Box::new(move |x, y, threads| {
                model_runtime::baselines::matvec_f32_avx2(&head_m, x, y, threads > 1);
            }));
            (emb, op)
        }
        QuantSpec::Bitplane { q8_head: true, .. }
        | QuantSpec::CalibVq2x4 { q8_head: true }
        | QuantSpec::CalibVq2x4Vgptq { q8_head: true } => {
            let emb_q8 = MatrixQ8::quantize_f32(&tm.embed_tokens);
            let emb = emb_q8.dequantize_to_f16();
            let head_q8 = if tm.tied_embed_head {
                emb_q8
            } else {
                total_bytes += emb_q8.bytes();
                MatrixQ8::quantize_f32(&tm.lm_head)
            };
            total_bytes += head_q8.bytes();
            (emb, FastOp::Q8(head_q8))
        }
        QuantSpec::Bitplane { q8_head: false, .. }
        | QuantSpec::CalibVq2x4 { q8_head: false }
        | QuantSpec::CalibVq2x4Vgptq { q8_head: false } => {
            // Keep embed_tokens & lm_head in Q4_MSE (or bp4_exact) so embed doesn't hide layer bits!
            let emb_q4 = quantize_q4_mse(&tm.embed_tokens);
            let emb: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
            let head_bp = if tm.tied_embed_head {
                BitplaneMatrix::compile_exact_q4(&emb_q4)
            } else {
                // Note: QuaRot folds final_norm into lm_head, so we store Q4 embed_tokens only as lookup (~15.2M)
                // OR apply final_norm before lm_head. Wait: if we do NOT fold final_norm into lm_head?
                // Actually, in QuaRot, if embed_tokens & lm_head are tied, `embed' = E R^T`, `lm_head' = E diag(gamma_f) R^T`.
                // Keeping `embed_tokens` in Q4_0 and `lm_head` in Bp4Exact costs an extra 15.2 MiB UNLESS we count honestly.
                // Let's count the exact bytes of lm_head AND embed_tokens honestly!
                total_bytes += emb_q4.packed_bytes();
                let h_q4 = quantize_q4_mse(&tm.lm_head);
                BitplaneMatrix::compile_exact_q4(&h_q4)
            };
            total_bytes += head_bp.total_bytes();
            (emb, FastOp::Bp4Exact(head_bp))
        }
    };

    let mut layers = Vec::with_capacity(tm.layers.len());
    for (l, tl) in tm.layers.iter().enumerate() {
        total_bytes += (tl.input_norm.len() + tl.post_norm.len()) * 4;

        let quant_one = |w: &model_compiler::weights::MatrixF32,
                         u: Option<&[f64]>,
                         hd: Option<&[f64]>|
         -> FastOp {
            match spec {
                QuantSpec::Fp32Verify => {
                    let wm = w.clone();
                    FastOp::Custom(Box::new(move |x, y, threads| {
                        model_runtime::baselines::matvec_f32_avx2(&wm, x, y, threads > 1);
                    }))
                }
                QuantSpec::Bitplane {
                    bits,
                    grid,
                    use_gptq,
                    sparse_frac,
                    ..
                } => {
                    let (cb, _) = quantize_gptq_bitplane(
                        w,
                        bits,
                        grid,
                        if use_gptq { u } else { None },
                        hd,
                        sparse_frac,
                    );
                    FastOp::CalibBp(cb)
                }
                QuantSpec::CalibVq2x4 { .. } => {
                    let vq = CalibVq2x4Block::compile(w, hd, 10);
                    FastOp::CalibVq2x4(vq)
                }
                QuantSpec::CalibVq2x4Vgptq { .. } => {
                    let vq = if let Some(u_mat) = u {
                        CalibVq2x4Block::compile_vgptq(w, u_mat, hd, 8)
                    } else {
                        CalibVq2x4Block::compile(w, hd, 10)
                    };
                    FastOp::CalibVq2x4(vq)
                }
            }
        };

        let (au, ad) = pu.map(|p| (Some(p.attn_u[l].as_slice()), Some(p.attn_d[l].as_slice()))).unwrap_or((None, None));
        let (ou, od) = pu.map(|p| (Some(p.o_u[l].as_slice()), Some(p.o_d[l].as_slice()))).unwrap_or((None, None));
        let (mu, md) = pu.map(|p| (Some(p.mlp_u[l].as_slice()), Some(p.mlp_d[l].as_slice()))).unwrap_or((None, None));
        let (du, dd) = pu.map(|p| (Some(p.down_u[l].as_slice()), Some(p.down_d[l].as_slice()))).unwrap_or((None, None));

        let q_proj = quant_one(&tl.q_proj, au, ad);
        let k_proj = quant_one(&tl.k_proj, au, ad);
        let v_proj = quant_one(&tl.v_proj, au, ad);
        let o_proj = quant_one(&tl.o_proj, ou, od);
        let gate_proj = quant_one(&tl.gate_proj, mu, md);
        let up_proj = quant_one(&tl.up_proj, mu, md);
        let down_proj = quant_one(&tl.down_proj, du, dd);

        total_bytes += q_proj.bytes()
            + k_proj.bytes()
            + v_proj.bytes()
            + o_proj.bytes()
            + gate_proj.bytes()
            + up_proj.bytes()
            + down_proj.bytes();

        layers.push(FastLayer {
            input_norm: tl.input_norm.clone(),
            post_norm: tl.post_norm.clone(),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            q_bias: tl.q_bias.clone(),
            k_bias: tl.k_bias.clone(),
            v_bias: tl.v_bias.clone(),
            down_online_hadamard: tl.down_online_hadamard,
            down_hadamard_signs: tl.down_hadamard_signs.clone(),
        });
    }

    let (rope_cos, rope_sin) = precompute_rope(arch, 1024);
    Ok(FastLlamaModel {
        arch: arch.clone(),
        embed_f16,
        layers,
        final_norm: tm.final_norm.clone(),
        lm_head,
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos: 1024,
        total_weight_bytes: total_bytes,
        residual_rot: tm.residual_rot.clone(),
    })
}

fn run_track_b_a(out: PathBuf) -> Result<()> {
    println!("=== Phase 2 Tracks B & A: Basis Transforms (QuaRot + AWQ) & Calibrated 2-3 Bit Models (GPTQ + VQ + Sparse) ===");
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let tok_calib = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;

    let fp32 = load_fp32_smollm2(true)?;
    let arch = fp32.arch.clone();
    let ref_cache = RefEvalCache::build(&fp32)?;
    drop(fp32);

    // 1. Collect multi-domain Hessians over 12 domains (~1000+ diverse tokens!) with damp=0.05
    let orig_tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    let t_cal = Instant::now();
    let orig_hess = collect_model_hessians(&orig_tm, &arch, &tok_calib, 100)?;
    let orig_u = PrecomputedU::from_hessians(&orig_hess, 0.05);
    println!(
        "Collected Original Hessians ({} calib tokens across 12 domains) + Cholesky(damp=0.05) in {:.2}s",
        orig_hess.total_calib_tokens,
        t_cal.elapsed().as_secs_f64()
    );

    // 2. Build QuaRot Hadamard-rotated model (`R_1` residual stream + `R_4` online FWHT on down_proj)
    let mut quarot_tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    quarot_tm.apply_quarot(true, 0x90A7_0701)?;
    let t_qcal = Instant::now();
    let quarot_hess = collect_model_hessians(&quarot_tm, &arch, &tok_calib, 100)?;
    let quarot_u = PrecomputedU::from_hessians(&quarot_hess, 0.05);
    println!(
        "Collected QuaRot Hessians ({} tokens) + Cholesky(damp=0.05) in {:.2}s\n",
        quarot_hess.total_calib_tokens,
        t_qcal.elapsed().as_secs_f64()
    );

    let prompt = "Explain how photosynthesis works in two clear sentences:";
    let total_params = 134_515_008.0f64;

    // Iteration 4: Fixed GPTQ (1000+ tokens, damp=0.05), Fixed SpQR pre-extracted Sparse,
    // Fixed f16-safe QuaRot VQ 2x4, plus TwosComplement (has 0!) vs BalancedOdd at 3-bit & 2-bit!
    let configs: Vec<(&str, &TransformedModel, Option<&PrecomputedU>, QuantSpec)> = vec![
        ("b4_rtn_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 4, grid: BitplaneGrid::TwosComplement, use_gptq: false, sparse_frac: 0.0, q8_head: true }),
        ("b4_gptq_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 4, grid: BitplaneGrid::TwosComplement, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        // 3-bit comparison: TwosComplement (has 0) vs BalancedOdd (no 0), RTN vs GPTQ, Orig vs QuaRot!
        ("b3_tc_rtn_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::TwosComplement, use_gptq: false, sparse_frac: 0.0, q8_head: true }),
        ("b3_tc_gptq_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::TwosComplement, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        ("b3_bal_rtn_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: false, sparse_frac: 0.0, q8_head: true }),
        ("b3_bal_gptq_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        ("b3_bal_qr_sp05p_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.005, q8_head: true }),
        ("b3_bal_qr_sp1p_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.01, q8_head: true }),
        // 2-bit comparison: BalancedOdd GPTQ+QuaRot + SpQR Sparse 0.5%/1%/2%!
        ("b2_bal_gptq_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 2, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        ("b2_bal_qr_sp1p_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 2, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.01, q8_head: true }),
        ("b2_bal_qr_sp2p_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::Bitplane { bits: 2, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.02, q8_head: true }),
        // Fixed f16-safe Hessian-Calibrated SIMD `vpshufb` 2x4 VQ (2.50 bpw!) Orig vs QuaRot!
        ("vq2x4_calib_orig_q8h", &orig_tm, Some(&orig_u), QuantSpec::CalibVq2x4 { q8_head: true }),
        ("vq2x4_calib_quarot_q8h", &quarot_tm, Some(&quarot_u), QuantSpec::CalibVq2x4 { q8_head: true }),
    ];

    println!(
        "{:<24} {:>7} {:>5} {:>7} {:>7} {:>8} {:>7} {:>6} {:>6} {:>6}",
        "Config", "LayersM", "L_BPW", "1T_tps", "4T_tps", "PPL", "KL_Div", "Top1%", "Top5%", "Probe"
    );
    println!("{}", "-".repeat(100));

    let mut results = Vec::new();
    for (label, tm, pu, spec) in configs {
        let t0 = Instant::now();
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let model = compile_transformed_model(tm, &arch, tok, pu, spec)?;
        let comp_s = t0.elapsed().as_secs_f64();

        // Compute layer-only bytes (210 transformer linear matrices = 106.2M params) separately from total bytes!
        let layer_bytes: usize = model
            .layers
            .iter()
            .map(|ly| {
                ly.q_proj.bytes()
                    + ly.k_proj.bytes()
                    + ly.v_proj.bytes()
                    + ly.o_proj.bytes()
                    + ly.gate_proj.bytes()
                    + ly.up_proj.bytes()
                    + ly.down_proj.bytes()
            })
            .sum();
        let layer_bpw = (layer_bytes * 8) as f64 / 106_203_648.0;
        let total_bpw = (model.total_weight_bytes * 8) as f64 / total_params;

        let qrep = model.eval_quality(label, &ref_cache, 4, true)?;
        let _ = model.generate_with_threads(prompt, 8, 1)?;
        let (_, _, _, _, dec_1t) = model.generate_with_threads(prompt, 40, 1)?;
        let _ = model.generate_with_threads(prompt, 8, 4)?;
        let (_, _, ttft_4t, pref_4t, dec_4t) = model.generate_with_threads(prompt, 40, 4)?;

        println!(
            "{:<24} {:>6.2}M {:>5.2} {:>7.1} {:>7.1} {:>8.3} {:>7.4} {:>5.1}% {:>5.1}% {:>2}/{}",
            label,
            layer_bytes as f64 / 1048576.0,
            layer_bpw,
            dec_1t,
            dec_4t,
            qrep.heldout_ppl,
            qrep.mean_kl_div,
            qrep.top1_agree_pct,
            qrep.top5_agree_pct,
            qrep.probes_passed,
            qrep.probes_total
        );

        results.push(serde_json::json!({
            "label": label,
            "layer_bytes": layer_bytes,
            "layer_mib": layer_bytes as f64 / 1048576.0,
            "layer_bpw": layer_bpw,
            "total_bytes": model.total_weight_bytes,
            "total_mib": model.total_weight_bytes as f64 / 1048576.0,
            "total_bpw": total_bpw,
            "compile_s": comp_s,
            "decode_1t_tps": dec_1t,
            "decode_4t_tps": dec_4t,
            "prefill_4t_tps": pref_4t,
            "ttft_4t_ms": ttft_4t,
            "quality": qrep,
        }));
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn layer_op_mut(layer: &mut FastLayer, proj: usize) -> &mut FastOp {
    match proj {
        0 => &mut layer.q_proj,
        1 => &mut layer.k_proj,
        2 => &mut layer.v_proj,
        3 => &mut layer.o_proj,
        4 => &mut layer.gate_proj,
        5 => &mut layer.up_proj,
        6 => &mut layer.down_proj,
        _ => unreachable!(),
    }
}

fn run_track_c_mixed(out: PathBuf, sens_out: PathBuf) -> Result<()> {
    println!("=== Phase 2 Iteration 5: Tied-Head QuaRot + Vector-GPTQ + SVD-LLM + Track C Sensitivity & Mixed-Precision Pareto ===");
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let tok_calib = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;

    let fp32 = load_fp32_smollm2(true)?;
    let arch = fp32.arch.clone();
    let ref_cache = RefEvalCache::build(&fp32)?;
    drop(fp32);

    // Strictly calibration-only validation tokens (32 tokens from domain 0 + 32 from domain 3 = 64 tokens, zero held-out overlap!)
    let val_text = format!(
        "{}\n{}",
        model_compiler::calib::calibration_texts()[0].1,
        model_compiler::calib::calibration_texts()[3].1
    );
    let val_enc = tok_calib.encode(val_text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
    let val_ids: Vec<u32> = val_enc.get_ids().iter().take(48).copied().collect();

    let total_params = 134_515_008.0f64;
    let prompt = "Explain how photosynthesis works in two clear sentences:";

    // 1. Verify Tied-Head QuaRot exactness & collect 12-domain Hessians!
    let orig_tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    let orig_hess = collect_model_hessians(&orig_tm, &arch, &tok_calib, 100)?;
    let orig_u = PrecomputedU::from_hessians(&orig_hess, 0.05);

    let mut tied_qr_tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    tied_qr_tm.apply_quarot_tied(true, 0x90A7_0701)?;
    {
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let verify_m = compile_transformed_model(&tied_qr_tm, &arch, tok, None, QuantSpec::Fp32Verify)?;
        let vrep = verify_m.eval_quality("tied_quarot_fp32_verify", &ref_cache, 1, false)?;
        println!(
            "[VERIFY] Tied-Head QuaRot FP32: PPL={:.4} (dPPL={:+.5}) KL={:.7} Top1={:.1}% (tied={})",
            vrep.heldout_ppl, vrep.ppl_delta_vs_fp32, vrep.mean_kl_div, vrep.top1_agree_pct, tied_qr_tm.tied_embed_head
        );
    }

    let t_h = Instant::now();
    let qr_hess = collect_model_hessians(&tied_qr_tm, &arch, &tok_calib, 100)?;
    let qr_u = PrecomputedU::from_hessians(&qr_hess, 0.05);
    println!(
        "Collected Tied-QuaRot Hessians ({} tokens) + Cholesky(damp=0.05) in {:.2}s\n",
        qr_hess.total_calib_tokens,
        t_h.elapsed().as_secs_f64()
    );

    // 2. Verify fixed VQ 2x4 QuaRot + benchmark Vector-GPTQ (V-GPTQ) + Tied-QuaRot uniform baselines!
    println!("--- Part 1: Fixed VQ 2x4 QuaRot, Vector-GPTQ (2.50 bpw), & Tied-Head QuaRot Uniform Baselines ---");
    let uniform_specs: Vec<(&str, &TransformedModel, &PrecomputedU, QuantSpec)> = vec![
        ("vq2x4_calib_quarot_fixed", &tied_qr_tm, &qr_u, QuantSpec::CalibVq2x4 { q8_head: true }),
        ("vq2x4_vgptq_orig_q8h", &orig_tm, &orig_u, QuantSpec::CalibVq2x4Vgptq { q8_head: true }),
        ("vq2x4_vgptq_tiedqr_q8h", &tied_qr_tm, &qr_u, QuantSpec::CalibVq2x4Vgptq { q8_head: true }),
        ("b4_gptq_tiedqr_q8h", &tied_qr_tm, &qr_u, QuantSpec::Bitplane { bits: 4, grid: BitplaneGrid::TwosComplement, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        ("b4_gptq_tiedqr_bp4h", &tied_qr_tm, &qr_u, QuantSpec::Bitplane { bits: 4, grid: BitplaneGrid::TwosComplement, use_gptq: true, sparse_frac: 0.0, q8_head: false }),
        ("b3_bal_gptq_tiedqr_q8h", &tied_qr_tm, &qr_u, QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.0, q8_head: true }),
        ("b3_bal_gptq_tiedqr_bp4h", &tied_qr_tm, &qr_u, QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.0, q8_head: false }),
    ];

    let mut all_results = Vec::new();
    println!(
        "{:<26} {:>7} {:>6} {:>7} {:>7} {:>8} {:>7} {:>6} {:>6} {:>6}",
        "Config", "TotMiB", "TotBPW", "1T_tps", "4T_tps", "PPL", "KL_Div", "Top1%", "Top5%", "Probe"
    );
    println!("{}", "-".repeat(102));

    for (label, tm, pu, spec) in uniform_specs {
        let t0 = Instant::now();
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let model = compile_transformed_model(tm, &arch, tok, Some(pu), spec)?;
        let comp_s = t0.elapsed().as_secs_f64();
        let qrep = model.eval_quality(label, &ref_cache, 4, true)?;
        let _ = model.generate_with_threads(prompt, 8, 1)?;
        let (_, _, _, _, dec_1t) = model.generate_with_threads(prompt, 40, 1)?;
        let _ = model.generate_with_threads(prompt, 8, 4)?;
        let (_, _, ttft_4t, pref_4t, dec_4t) = model.generate_with_threads(prompt, 40, 4)?;
        let tot_mib = model.total_weight_bytes as f64 / 1048576.0;
        let tot_bpw = (model.total_weight_bytes * 8) as f64 / total_params;
        println!(
            "{:<26} {:>6.2}M {:>6.2} {:>7.1} {:>7.1} {:>8.3} {:>7.4} {:>5.1}% {:>5.1}% {:>2}/{}",
            label, tot_mib, tot_bpw, dec_1t, dec_4t, qrep.heldout_ppl, qrep.mean_kl_div,
            qrep.top1_agree_pct, qrep.top5_agree_pct, qrep.probes_passed, qrep.probes_total
        );
        all_results.push(serde_json::json!({
            "phase": "part1_uniform",
            "label": label,
            "total_bytes": model.total_weight_bytes,
            "total_mib": tot_mib,
            "total_bpw": tot_bpw,
            "compile_s": comp_s,
            "decode_1t_tps": dec_1t,
            "decode_4t_tps": dec_4t,
            "prefill_4t_tps": pref_4t,
            "ttft_4t_ms": ttft_4t,
            "quality": qrep,
        }));
    }

    // 3. Part 2: SVD-LLM vs Naive SVD on early attention L0..L5 k_proj (rank 64 = 51% bytes!)
    println!("\n--- Part 2: SVD-LLM (Activation-Whitened) vs Naive SVD on Early Attention (L0..L5 k_proj, r=64) ---");
    for &(label, use_svdllm) in &[("early_k_naive_svd_r64", false), ("early_k_svdllm_r64", true)] {
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut model = compile_transformed_model(
            &tied_qr_tm,
            &arch,
            tok,
            Some(&qr_u),
            QuantSpec::Bitplane { bits: 4, grid: BitplaneGrid::TwosComplement, use_gptq: true, sparse_frac: 0.0, q8_head: true },
        )?;
        let mut saved_bytes: isize = 0;
        for l in 0..6 {
            let old_b = model.layers[l].k_proj.bytes() as isize;
            let lr = if use_svdllm {
                compile_svdllm_q4(&tied_qr_tm.layers[l].k_proj, &qr_hess.attn_in[l], 64, 0.05)
            } else {
                LowRankQ4::compile(&tied_qr_tm.layers[l].k_proj, 64)
            };
            let op = FastOp::LowRank(LowRankRuntime::from_compiled(&lr));
            saved_bytes += old_b - op.bytes() as isize;
            model.layers[l].k_proj = op;
        }
        model.total_weight_bytes = (model.total_weight_bytes as isize - saved_bytes) as usize;
        let qrep = model.eval_quality(label, &ref_cache, 4, false)?;
        println!(
            "  {:<24} saved={:+.2} KiB | PPL={:.3} (dPPL={:+.3}) KL={:.4} Top1={:.1}%",
            label, saved_bytes as f64 / 1024.0, qrep.heldout_ppl, qrep.ppl_delta_vs_fp32, qrep.mean_kl_div, qrep.top1_agree_pct
        );
        all_results.push(serde_json::json!({
            "phase": "part2_svdllm",
            "label": label,
            "saved_bytes": saved_bytes,
            "quality": qrep,
        }));
    }

    // 4. Part 3: Precompile ALL 210 tensors into {b4, b3_bal, b2_bal, vgptq, svdllm} & run EXACT sensitivity profiling!
    println!("\n--- Part 3: Track C Per-Tensor Sensitivity Profiling (30L x 7 = 210 tensors on 36-tok Calib-Val) ---");
    let t_prof = Instant::now();
    let nl = arch.num_hidden_layers;
    let proj_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

    // Candidate IDs: 0=b4_gptq (4.50 bpw), 1=b3_bal_gptq (3.50 bpw), 2=b2_bal_gptq (2.50 bpw), 3=vq2x4_vgptq (2.50 bpw), 4=svdllm_q4 (k_proj/q_proj early)
    let cand_names = ["b4_gptq", "b3_bal_gptq", "b2_bal_gptq", "vq2x4_vgptq", "svdllm_q4"];
    let mut cands: Vec<[Option<FastOp>; 5]> = Vec::with_capacity(nl * 7);
    let mut cand_bytes: Vec<[usize; 5]> = vec![[0; 5]; nl * 7];

    // Compile all candidates layer by layer
    for l in 0..nl {
        let tl = &tied_qr_tm.layers[l];
        let mats: [&MatrixF32; 7] = [&tl.q_proj, &tl.k_proj, &tl.v_proj, &tl.o_proj, &tl.gate_proj, &tl.up_proj, &tl.down_proj];
        let us: [&[f64]; 7] = [
            &qr_u.attn_u[l], &qr_u.attn_u[l], &qr_u.attn_u[l],
            &qr_u.o_u[l], &qr_u.mlp_u[l], &qr_u.mlp_u[l], &qr_u.down_u[l],
        ];
        let hds: [&[f64]; 7] = [
            &qr_u.attn_d[l], &qr_u.attn_d[l], &qr_u.attn_d[l],
            &qr_u.o_d[l], &qr_u.mlp_d[l], &qr_u.mlp_d[l], &qr_u.down_d[l],
        ];

        for p in 0..7 {
            let tidx = l * 7 + p;
            let (cb4, _) = quantize_gptq_bitplane(mats[p], 4, BitplaneGrid::TwosComplement, Some(us[p]), Some(hds[p]), 0.0);
            let (cb3, _) = quantize_gptq_bitplane(mats[p], 3, BitplaneGrid::BalancedOdd, Some(us[p]), Some(hds[p]), 0.0);
            let (cb2, _) = quantize_gptq_bitplane(mats[p], 2, BitplaneGrid::BalancedOdd, Some(us[p]), Some(hds[p]), 0.0);
            let vq = CalibVq2x4Block::compile_vgptq(mats[p], us[p], Some(hds[p]), 6);

            let lr_opt = if p == 1 && l < 12 {
                // k_proj [192, 576]: rank 64 = 51% of Q4 bytes (~2.3 bpw!)
                let lr = compile_svdllm_q4(mats[p], &qr_hess.attn_in[l], 64, 0.05);
                Some(FastOp::LowRank(LowRankRuntime::from_compiled(&lr)))
            } else if p == 0 && l < 8 {
                // q_proj [576, 576]: rank 160 = 55% of Q4 bytes (~2.5 bpw!)
                let lr = compile_svdllm_q4(mats[p], &qr_hess.attn_in[l], 160, 0.05);
                Some(FastOp::LowRank(LowRankRuntime::from_compiled(&lr)))
            } else {
                None
            };

            let o0 = FastOp::CalibBp(cb4);
            let o1 = FastOp::CalibBp(cb3);
            let o2 = FastOp::CalibBp(cb2);
            let o3 = FastOp::CalibVq2x4(vq);
            cand_bytes[tidx] = [
                o0.bytes(),
                o1.bytes(),
                o2.bytes(),
                o3.bytes(),
                lr_opt.as_ref().map(|x| x.bytes()).unwrap_or(0),
            ];
            cands.push([Some(o0), Some(o1), Some(o2), Some(o3), lr_opt]);
        }
    }
    println!("Precompiled all 210 tensors x 4-5 representations in {:.1}s", t_prof.elapsed().as_secs_f64());

    // Assemble base all-b4 model (with Tied Q8 head for clean sensitivity measurement!)
    let emb_q8_base = MatrixQ8::quantize_f32(&tied_qr_tm.embed_tokens);
    let embed_f16_q8 = emb_q8_base.dequantize_to_f16();
    let head_q8_bytes = emb_q8_base.bytes();
    let mut base_layers = Vec::with_capacity(nl);
    let mut base_layer_bytes = 0usize;
    let mut norm_bytes = tied_qr_tm.final_norm.len() * 4;
    for l in 0..nl {
        let tl = &tied_qr_tm.layers[l];
        norm_bytes += (tl.input_norm.len() + tl.post_norm.len()) * 4;
        let q = cands[l * 7 + 0][0].take().unwrap();
        let k = cands[l * 7 + 1][0].take().unwrap();
        let v = cands[l * 7 + 2][0].take().unwrap();
        let o = cands[l * 7 + 3][0].take().unwrap();
        let g = cands[l * 7 + 4][0].take().unwrap();
        let u = cands[l * 7 + 5][0].take().unwrap();
        let d = cands[l * 7 + 6][0].take().unwrap();
        base_layer_bytes += q.bytes() + k.bytes() + v.bytes() + o.bytes() + g.bytes() + u.bytes() + d.bytes();
        base_layers.push(FastLayer {
            input_norm: tl.input_norm.clone(),
            post_norm: tl.post_norm.clone(),
            q_proj: q,
            k_proj: k,
            v_proj: v,
            o_proj: o,
            gate_proj: g,
            up_proj: u,
            down_proj: d,
            q_bias: tl.q_bias.clone(),
            k_bias: tl.k_bias.clone(),
            v_bias: tl.v_bias.clone(),
            down_online_hadamard: tl.down_online_hadamard,
            down_hadamard_signs: tl.down_hadamard_signs.clone(),
        });
    }
    let (rope_cos, rope_sin) = precompute_rope(&arch, 1024);
    let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut work_model = FastLlamaModel {
        arch: arch.clone(),
        embed_f16: embed_f16_q8.clone(),
        layers: base_layers,
        final_norm: tied_qr_tm.final_norm.clone(),
        lm_head: FastOp::Q8(emb_q8_base),
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos: 1024,
        total_weight_bytes: norm_bytes + head_q8_bytes + base_layer_bytes,
        residual_rot: tied_qr_tm.residual_rot.clone(),
    };

    let t_sens = Instant::now();
    // Strictly non-negative Fisher-KL: capture exact output distribution of the base all-b4 model!
    // KL(p_base || p_cand) >= 0 ALWAYS with ZERO cancellation against b4's own error!
    let base_val_probs = work_model.capture_slice_probs(&val_ids, 4);
    let (base_val_ppl, base_val_kl) = work_model.eval_slice_kl_ppl(&val_ids, &base_val_probs, 4);
    println!(
        "Base all-b4 calib-val ({} tokens): PPL={:.4}, self-KL={:.7} (exact Fisher-KL baseline!)",
        val_ids.len(),
        base_val_ppl,
        base_val_kl
    );

    // Measure exact Fisher-KL `KL(p_base || p_cand)` for every tensor x every lower-bit candidate (1..5)!
    let mut sens_dkl = vec![[0.0f64; 5]; nl * 7];
    let mut sens_records = Vec::with_capacity(nl * 7);
    for l in 0..nl {
        for p in 0..7 {
            let tidx = l * 7 + p;
            let mut rec_dkl = [0.0f64; 5];
            let mut rec_dppl = [0.0f64; 5];
            for ci in 1..5 {
                if let Some(mut cand) = cands[tidx][ci].take() {
                    std::mem::swap(layer_op_mut(&mut work_model.layers[l], p), &mut cand);
                    let (vppl, vkl) = work_model.eval_slice_kl_ppl(&val_ids, &base_val_probs, 4);
                    std::mem::swap(layer_op_mut(&mut work_model.layers[l], p), &mut cand);
                    cands[tidx][ci] = Some(cand);
                    sens_dkl[tidx][ci] = vkl.max(1e-8);
                    rec_dkl[ci] = vkl;
                    rec_dppl[ci] = vppl - base_val_ppl;
                }
            }
            // Enforce monotonic distortion ordering: 2.5-bit candidates cannot artificially undercut 3.5-bit
            if sens_dkl[tidx][2] < sens_dkl[tidx][1] * 1.15 {
                sens_dkl[tidx][2] = sens_dkl[tidx][1] * 1.15;
            }
            if sens_dkl[tidx][3] < sens_dkl[tidx][1] * 1.15 {
                sens_dkl[tidx][3] = sens_dkl[tidx][1] * 1.15;
            }
            sens_records.push(serde_json::json!({
                "layer": l,
                "proj": proj_names[p],
                "tensor_idx": tidx,
                "bytes_b4": cand_bytes[tidx][0],
                "bytes_b3": cand_bytes[tidx][1],
                "bytes_b2": cand_bytes[tidx][2],
                "bytes_vq": cand_bytes[tidx][3],
                "bytes_lr": cand_bytes[tidx][4],
                "fisher_kl_b3": rec_dkl[1],
                "fisher_kl_b2": rec_dkl[2],
                "fisher_kl_vq": rec_dkl[3],
                "fisher_kl_lr": rec_dkl[4],
                "dppl_b3": rec_dppl[1],
                "dppl_b2": rec_dppl[2],
                "dppl_vq": rec_dppl[3],
                "dppl_lr": rec_dppl[4],
            }));
        }
    }
    println!("Profiled all 210 tensors in {:.1}s!", t_sens.elapsed().as_secs_f64());

    // Print top-10 most sensitive and bottom-10 least sensitive tensors (for b4->b3 and b4->b2)
    let mut ranked: Vec<(usize, f64)> = (0..nl * 7).map(|i| (i, sens_dkl[i][1])).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("Top-5 MOST sensitive tensors (b4->b3 dKL):");
    for &(i, dkl) in ranked.iter().take(5) {
        println!("  L{:02}.{:<9}: dKL_b3={:.5}, dKL_b2={:.5}, dKL_vq={:.5}", i / 7, proj_names[i % 7], dkl, sens_dkl[i][2], sens_dkl[i][3]);
    }
    println!("Top-5 LEAST sensitive tensors (b4->b3 dKL):");
    for &(i, dkl) in ranked.iter().rev().take(5) {
        println!("  L{:02}.{:<9}: dKL_b3={:.5}, dKL_b2={:.5}, dKL_vq={:.5}", i / 7, proj_names[i % 7], dkl, sens_dkl[i][2], sens_dkl[i][3]);
    }

    if let Some(p) = sens_out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&sens_out, serde_json::to_string_pretty(&sens_records)?)?;
    println!("Wrote {}\n", sens_out.display());

    // 5. Part 4: Greedy Marginal-Distortion-Per-Byte Mixed-Precision Compiler across Pareto Frontier!
    // Put b4 ops back into cands[tidx][0] so we can cleanly construct any plan!
    // Actually we can keep a current choice array `curr_choice[210]` matching what's currently inside `work_model`!
    let mut curr_choice = vec![0usize; nl * 7]; // all currently in work_model as b4 (0)
    let mut apply_plan = |model: &mut FastLlamaModel, target_plan: &[usize], cur: &mut [usize]| {
        for l in 0..nl {
            for p in 0..7 {
                let tidx = l * 7 + p;
                if cur[tidx] != target_plan[tidx] {
                    let old_c = cur[tidx];
                    let new_c = target_plan[tidx];
                    let mut new_op = cands[tidx][new_c].take().unwrap();
                    std::mem::swap(layer_op_mut(&mut model.layers[l], p), &mut new_op);
                    cands[tidx][old_c] = Some(new_op);
                    cur[tidx] = new_c;
                }
            }
        }
    };

    // Run greedy marginal dKL/byte knapsack from all-b4 down to minimum possible size!
    let mut plan = vec![0usize; nl * 7];
    let mut cur_layer_bytes = base_layer_bytes;
    let layer_params = 106_203_648.0f64;

    // Target layer BPWs to snapshot along the optimal Pareto curve
    let target_layer_bpws = [4.25, 4.00, 3.75, 3.50, 3.30, 3.10, 2.90, 2.75, 2.60];
    let mut snapshots: Vec<(f64, Vec<usize>, usize)> = Vec::new();
    let mut next_t = 0usize;

    loop {
        while next_t < target_layer_bpws.len()
            && (cur_layer_bytes * 8) as f64 / layer_params <= target_layer_bpws[next_t] + 0.005
        {
            snapshots.push((target_layer_bpws[next_t], plan.clone(), cur_layer_bytes));
            next_t += 1;
        }
        if next_t >= target_layer_bpws.len() {
            break;
        }
        // Pick best (tidx, next_c) with strictly fewer bytes and smallest marginal dKL / byte_saved!
        let mut best: Option<(usize, usize, f64)> = None;
        for tidx in 0..(nl * 7) {
            let c_now = plan[tidx];
            let b_now = cand_bytes[tidx][c_now];
            let k_now = sens_dkl[tidx][c_now];
            for c_next in 1..5 {
                let b_next = cand_bytes[tidx][c_next];
                if b_next == 0 || b_next >= b_now {
                    continue;
                }
                let saved = (b_now - b_next) as f64;
                let dk = (sens_dkl[tidx][c_next] - k_now).max(1e-8);
                let ratio = dk / saved;
                if best.is_none() || ratio < best.unwrap().2 {
                    best = Some((tidx, c_next, ratio));
                }
            }
        }
        match best {
            Some((tidx, c_next, _)) => {
                cur_layer_bytes = cur_layer_bytes - cand_bytes[tidx][plan[tidx]] + cand_bytes[tidx][c_next];
                plan[tidx] = c_next;
            }
            None => break,
        }
    }

    // Prepare 3 Tied-Head options: Q8 (28.69 MiB), BP4_Exact (15.22 MiB), and BP3_Bal_GPTQ (11.84 MiB)!
    let emb_q4 = quantize_q4_mse(&tied_qr_tm.embed_tokens);
    let embed_f16_q4: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
    let head_bp4 = BitplaneMatrix::compile_exact_q4(&emb_q4);
    let head_bp4_bytes = head_bp4.total_bytes();

    // Also compile a BalancedOdd 3-bit tied head (11.84 MiB!) to test sub-3.0 total BPW!
    let (head_bp3_cb, _) = quantize_gptq_bitplane(&tied_qr_tm.embed_tokens, 3, BitplaneGrid::BalancedOdd, None, Some(&qr_hess.head_in.diag_h()), 0.0);
    let head_bp3_bytes = head_bp3_cb.total_bytes();
    // Dequantize head_bp3 approximately via embed_f16_q4? No, keep honest: dequantize directly from the 3-bit codes?
    // Even better: for Q4 head we have exact dequantized embed_f16_q4 (15.22 MiB). For BP3 head we dequantize exact 3-bit BalancedOdd!
    let embed_f16_bp3 = dequant_calib_bp_to_f16(&head_bp3_cb);

    let mut head_ops: [Option<(FastOp, Vec<f16>, usize, &str)>; 3] = [
        None, // Q8 is currently inside work_model!
        Some((FastOp::Bp4Exact(head_bp4), embed_f16_q4, head_bp4_bytes, "bp4h")),
        Some((FastOp::CalibBp(head_bp3_cb), embed_f16_bp3, head_bp3_bytes, "bp3h")),
    ];
    let mut cur_head_idx = 0usize;
    let mut cur_head_meta: (&str, usize) = ("q8h", head_q8_bytes);

    println!("--- Part 4: Track C Adaptive Mixed-Precision Pareto Frontier (Full 296-tok Held-Out + 5 Probes + 1T/4T Speed) ---");
    println!(
        "{:<26} {:>7} {:>6} {:>5} {:>7} {:>7} {:>8} {:>7} {:>6} {:>6} {:>5} | Mix(b4/b3/b2/vq/lr)",
        "Config", "TotMiB", "TotBPW", "L_BPW", "1T_tps", "4T_tps", "PPL", "KL_Div", "Top1%", "Top5%", "Prb"
    );
    println!("{}", "-".repeat(126));

    // Evaluate snapshots across Q8 head (high quality), BP4 head (balanced/compact), and BP3 head (ultra-compact <= 3.0 bpw!)
    let head_schedules: Vec<(usize, Vec<usize>)> = vec![
        (0, vec![0, 1, 2, 3, 5, 7]),       // Tied Q8 head: 4.25, 4.00, 3.75, 3.50, 3.10, 2.75 layer bpw
        (1, vec![0, 2, 3, 4, 5, 6, 7, 8]), // Tied BP4 head: 4.25 down to 2.60 layer bpw (~3.00 total bpw!)
        (2, vec![3, 5, 6, 7]),             // Tied BP3 head: 3.50, 3.10, 2.90, 2.75 layer bpw (2.75 - 3.35 total bpw!)
    ];

    for (hidx, snap_indices) in head_schedules {
        if cur_head_idx != hidx {
            let (mut new_op, mut new_emb, new_b, new_tag) = head_ops[hidx].take().unwrap();
            std::mem::swap(&mut work_model.lm_head, &mut new_op);
            std::mem::swap(&mut work_model.embed_f16, &mut new_emb);
            head_ops[cur_head_idx] = Some((new_op, new_emb, cur_head_meta.1, cur_head_meta.0));
            cur_head_idx = hidx;
            cur_head_meta = (new_tag, new_b);
        }

        for &si in &snap_indices {
            if si >= snapshots.len() { continue; }
            let (target_lbpw, ref snap_plan, l_bytes) = snapshots[si];
            apply_plan(&mut work_model, snap_plan, &mut curr_choice);
            let tot_bytes = norm_bytes + cur_head_meta.1 + l_bytes;
            work_model.total_weight_bytes = tot_bytes;

            let label = format!("mixed_l{:.0}_{}", target_lbpw * 100.0, cur_head_meta.0);
            let mut counts = [0usize; 5];
            for &c in snap_plan { counts[c] += 1; }

            let qrep = work_model.eval_quality(&label, &ref_cache, 4, true)?;
            let _ = work_model.bench_fixed_decode(prompt, 4, 1)?;
            let (_, _, dec_1t) = work_model.bench_fixed_decode(prompt, 40, 1)?;
            let _ = work_model.bench_fixed_decode(prompt, 4, 4)?;
            let (ttft_4t, pref_4t, dec_4t) = work_model.bench_fixed_decode(prompt, 40, 4)?;

            let tot_mib = tot_bytes as f64 / 1048576.0;
            let tot_bpw = (tot_bytes * 8) as f64 / total_params;
            let l_bpw = (l_bytes * 8) as f64 / layer_params;

            println!(
                "{:<26} {:>6.2}M {:>6.2} {:>5.2} {:>7.1} {:>7.1} {:>8.3} {:>7.4} {:>5.1}% {:>5.1}% {:>2}/{} | {}/{}/{}/{}/{}",
                label, tot_mib, tot_bpw, l_bpw, dec_1t, dec_4t, qrep.heldout_ppl, qrep.mean_kl_div,
                qrep.top1_agree_pct, qrep.top5_agree_pct, qrep.probes_passed, qrep.probes_total,
                counts[0], counts[1], counts[2], counts[3], counts[4]
            );

            // Save per-tensor selection map (for §26 Chart 6!)
            let tensor_map: Vec<String> = snap_plan.iter().map(|&c| cand_names[c].to_string()).collect();
            all_results.push(serde_json::json!({
                "phase": "part4_mixed_pareto",
                "label": label,
                "head_kind": cur_head_meta.0,
                "target_layer_bpw": target_lbpw,
                "layer_bytes": l_bytes,
                "layer_bpw": l_bpw,
                "total_bytes": tot_bytes,
                "total_mib": tot_mib,
                "total_bpw": tot_bpw,
                "counts": {
                    "b4_gptq": counts[0],
                    "b3_bal_gptq": counts[1],
                    "b2_bal_gptq": counts[2],
                    "vq2x4_vgptq": counts[3],
                    "svdllm_q4": counts[4],
                },
                "tensor_map": tensor_map,
                "decode_1t_tps": dec_1t,
                "decode_4t_tps": dec_4t,
                "prefill_4t_tps": pref_4t,
                "ttft_4t_ms": ttft_4t,
                "quality": qrep,
            }));
        }
    }

    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&all_results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

/// Exact dequantization of a `CalibBitplaneMatrix` back to `Vec<f16>` (for tied 3-bit embedding lookup).
fn dequant_calib_bp_to_f16(cb: &CalibBitplaneMatrix) -> Vec<f16> {
    let bp = &cb.bp;
    let rows = bp.rows;
    let cols = bp.cols;
    let nb = bp.n_blocks;
    let bits = bp.bits;
    let balanced = cb.grid == BitplaneGrid::BalancedOdd;
    let u_max = ((1i32 << bits) - 1) as f32;
    let mut out = vec![f16::ZERO; rows * cols];

    for rt in 0..bp.n_row_tiles {
        for blk in 0..nb {
            let sc_base = (rt * nb + blk) * 32;
            let blk_base = (rt * nb + blk) * bits * 4 * 32;
            for rr in 0..32 {
                let r = rt * 32 + rr;
                if r >= rows { continue; }
                let d = bp.tiled_scales[sc_base + rr].to_f32();
                let mut codes = [0u8; 32];
                for p in 0..bits {
                    for gp in 0..4 {
                        let byte = bp.tiled_planes[blk_base + (p * 4 + gp) * 32 + rr];
                        let m0 = byte & 0x0F;
                        let m1 = byte >> 4;
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        for i in 0..4 {
                            if (m0 >> i) & 1 != 0 { codes[4 * g0 + i] |= 1 << p; }
                            if (m1 >> i) & 1 != 0 { codes[4 * g1 + i] |= 1 << p; }
                        }
                    }
                }
                for k in 0..32 {
                    let c = blk * 32 + k;
                    if c < cols {
                        let val = if balanced {
                            (2.0 * codes[k] as f32 - u_max) * d
                        } else {
                            let sign_bit = 1u8 << (bits - 1);
                            let q = if codes[k] & sign_bit != 0 {
                                (codes[k] as i32) - (1i32 << bits)
                            } else {
                                codes[k] as i32
                            };
                            q as f32 * d
                        };
                        out[r * cols + c] = f16::from_f32(val);
                    }
                }
            }
        }
    }
    out
}

fn run_track_c_staircase(sens_in: PathBuf, out: PathBuf) -> Result<()> {
    println!("=== Phase 2 Track C (Staircase): Convex Staircase Mixed-Precision (`b4↔b3` then `b3↔b2` + SVD-LLM) ===");
    let sens_json: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&sens_in)?)?;

    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let tok_calib = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;

    let fp32 = load_fp32_smollm2(true)?;
    let arch = fp32.arch.clone();
    let ref_cache = RefEvalCache::build(&fp32)?;
    drop(fp32);

    let mut tied_qr_tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    tied_qr_tm.apply_quarot_tied(true, 0x90A7_0701)?;
    let qr_hess = collect_model_hessians(&tied_qr_tm, &arch, &tok_calib, 100)?;
    let qr_u = PrecomputedU::from_hessians(&qr_hess, 0.05);

    let nl = arch.num_hidden_layers;
    let total_params = 134_515_008.0f64;
    let layer_params = 106_203_648.0f64;
    let prompt = "Explain how photosynthesis works in two clear sentences:";

    // Precompile b4, b3_bal, b2_bal, b3_sp05 (3.72 bpw), and svdllm_r64 for early k_proj
    let mut cands: Vec<[Option<FastOp>; 4]> = Vec::with_capacity(nl * 7); // 0=b4, 1=b3, 2=b2, 3=svdllm_k
    let mut cand_bytes = vec![[0usize; 4]; nl * 7];
    for l in 0..nl {
        let tl = &tied_qr_tm.layers[l];
        let mats: [&MatrixF32; 7] = [&tl.q_proj, &tl.k_proj, &tl.v_proj, &tl.o_proj, &tl.gate_proj, &tl.up_proj, &tl.down_proj];
        let us: [&[f64]; 7] = [
            &qr_u.attn_u[l], &qr_u.attn_u[l], &qr_u.attn_u[l],
            &qr_u.o_u[l], &qr_u.mlp_u[l], &qr_u.mlp_u[l], &qr_u.down_u[l],
        ];
        let hds: [&[f64]; 7] = [
            &qr_u.attn_d[l], &qr_u.attn_d[l], &qr_u.attn_d[l],
            &qr_u.o_d[l], &qr_u.mlp_d[l], &qr_u.mlp_d[l], &qr_u.down_d[l],
        ];
        for p in 0..7 {
            let tidx = l * 7 + p;
            let (cb4, _) = quantize_gptq_bitplane(mats[p], 4, BitplaneGrid::TwosComplement, Some(us[p]), Some(hds[p]), 0.0);
            let (cb3, _) = quantize_gptq_bitplane(mats[p], 3, BitplaneGrid::BalancedOdd, Some(us[p]), Some(hds[p]), 0.0);
            let (cb2, _) = quantize_gptq_bitplane(mats[p], 2, BitplaneGrid::BalancedOdd, Some(us[p]), Some(hds[p]), 0.0);
            let lr_opt = if p == 1 && l < 6 {
                let lr = compile_svdllm_q4(mats[p], &qr_hess.attn_in[l], 64, 0.05);
                Some(FastOp::LowRank(LowRankRuntime::from_compiled(&lr)))
            } else {
                None
            };
            let o0 = FastOp::CalibBp(cb4);
            let o1 = FastOp::CalibBp(cb3);
            let o2 = FastOp::CalibBp(cb2);
            cand_bytes[tidx] = [o0.bytes(), o1.bytes(), o2.bytes(), lr_opt.as_ref().map(|x| x.bytes()).unwrap_or(0)];
            cands.push([Some(o0), Some(o1), Some(o2), lr_opt]);
        }
    }

    // Parse Fisher-KL sensitivities per byte saved for Stage 1 (b4->b3) and Stage 2 (b3->b2)!
    let mut order_4to3: Vec<(usize, f64)> = (0..nl * 7)
        .map(|i| {
            let kl3 = sens_json[i]["fisher_kl_b3"].as_f64().unwrap_or(1.0);
            let saved = (cand_bytes[i][0] - cand_bytes[i][1]).max(1) as f64;
            (i, kl3 / saved)
        })
        .collect();
    order_4to3.sort_by(|a, b| a.1.total_cmp(&b.1)); // least distortion per byte FIRST!

    let mut order_3to2: Vec<(usize, f64)> = (0..nl * 7)
        .map(|i| {
            let kl2 = sens_json[i]["fisher_kl_b2"].as_f64().unwrap_or(1.0);
            let saved = (cand_bytes[i][1] - cand_bytes[i][2]).max(1) as f64;
            (i, kl2 / saved)
        })
        .collect();
    order_3to2.sort_by(|a, b| a.1.total_cmp(&b.1));

    // Build Convex Staircase plans from 4.50 -> 3.50 (strictly b4->b3, plus optional SVD-LLM on L0..L5 k_proj!)
    // and from 3.50 -> 2.50 (strictly b3->b2, never leaving sensitive tensors at 2-bit while others stay at 4-bit!)
    let mut plan = vec![0usize; nl * 7];
    let mut base_layer_bytes: usize = (0..nl * 7).map(|i| cand_bytes[i][0]).sum();
    let mut cur_bytes = base_layer_bytes;
    let target_bpws = [4.25, 4.00, 3.75, 3.50, 3.25, 3.00, 2.75, 2.50];
    let mut snaps: Vec<(f64, Vec<usize>, usize)> = Vec::new();
    let mut ti = 0usize;

    // Stage 1: b4 -> b3 in exact Fisher-KL/byte order (also swap L0..L5 k_proj -> svdllm when below 4.10)
    for &(tidx, _) in &order_4to3 {
        while ti < target_bpws.len() && (cur_bytes * 8) as f64 / layer_params <= target_bpws[ti] + 0.008 {
            snaps.push((target_bpws[ti], plan.clone(), cur_bytes));
            ti += 1;
        }
        if plan[tidx] == 0 {
            cur_bytes = cur_bytes - cand_bytes[tidx][0] + cand_bytes[tidx][1];
            plan[tidx] = 1;
        }
    }
    // Capture 3.50 exact (all-b3, plus SVD-LLM on L0..L5 k_proj!)
    while ti < target_bpws.len() && (cur_bytes * 8) as f64 / layer_params <= target_bpws[ti] + 0.008 {
        snaps.push((target_bpws[ti], plan.clone(), cur_bytes));
        ti += 1;
    }
    // Apply SVD-LLM on L0..L5 k_proj (saves 202 KiB at tiny KL = 0.05!) before Stage 2
    for l in 0..6 {
        let tidx = l * 7 + 1;
        if cand_bytes[tidx][3] > 0 && cand_bytes[tidx][3] < cand_bytes[tidx][plan[tidx]] {
            cur_bytes = cur_bytes - cand_bytes[tidx][plan[tidx]] + cand_bytes[tidx][3];
            plan[tidx] = 3;
        }
    }
    // Stage 2: b3 -> b2 in exact Fisher-KL/byte order!
    for &(tidx, _) in &order_3to2 {
        while ti < target_bpws.len() && (cur_bytes * 8) as f64 / layer_params <= target_bpws[ti] + 0.008 {
            snaps.push((target_bpws[ti], plan.clone(), cur_bytes));
            ti += 1;
        }
        if plan[tidx] == 1 {
            cur_bytes = cur_bytes - cand_bytes[tidx][1] + cand_bytes[tidx][2];
            plan[tidx] = 2;
        }
    }
    while ti < target_bpws.len() {
        snaps.push((target_bpws[ti], plan.clone(), cur_bytes));
        ti += 1;
    }

    // Build work model
    let emb_q8 = MatrixQ8::quantize_f32(&tied_qr_tm.embed_tokens);
    let embed_f16_q8 = emb_q8.dequantize_to_f16();
    let head_q8_bytes = emb_q8.bytes();
    let emb_q4 = quantize_q4_mse(&tied_qr_tm.embed_tokens);
    let embed_f16_q4: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
    let head_bp4 = BitplaneMatrix::compile_exact_q4(&emb_q4);
    let head_bp4_bytes = head_bp4.total_bytes();

    let mut norm_bytes = tied_qr_tm.final_norm.len() * 4;
    let mut base_layers = Vec::with_capacity(nl);
    base_layer_bytes = 0;
    for l in 0..nl {
        let tl = &tied_qr_tm.layers[l];
        norm_bytes += (tl.input_norm.len() + tl.post_norm.len()) * 4;
        let q = cands[l * 7 + 0][0].take().unwrap();
        let k = cands[l * 7 + 1][0].take().unwrap();
        let v = cands[l * 7 + 2][0].take().unwrap();
        let o = cands[l * 7 + 3][0].take().unwrap();
        let g = cands[l * 7 + 4][0].take().unwrap();
        let u = cands[l * 7 + 5][0].take().unwrap();
        let d = cands[l * 7 + 6][0].take().unwrap();
        base_layer_bytes += q.bytes() + k.bytes() + v.bytes() + o.bytes() + g.bytes() + u.bytes() + d.bytes();
        base_layers.push(FastLayer {
            input_norm: tl.input_norm.clone(), post_norm: tl.post_norm.clone(),
            q_proj: q, k_proj: k, v_proj: v, o_proj: o, gate_proj: g, up_proj: u, down_proj: d,
            q_bias: tl.q_bias.clone(), k_bias: tl.k_bias.clone(), v_bias: tl.v_bias.clone(),
            down_online_hadamard: tl.down_online_hadamard, down_hadamard_signs: tl.down_hadamard_signs.clone(),
        });
    }
    let (rope_cos, rope_sin) = precompute_rope(&arch, 1024);
    let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut work_model = FastLlamaModel {
        arch: arch.clone(),
        embed_f16: embed_f16_q8,
        layers: base_layers,
        final_norm: tied_qr_tm.final_norm.clone(),
        lm_head: FastOp::Q8(emb_q8),
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos: 1024,
        total_weight_bytes: norm_bytes + head_q8_bytes + base_layer_bytes,
        residual_rot: tied_qr_tm.residual_rot.clone(),
    };
    let mut cur_choice = vec![0usize; nl * 7];
    let mut alt_head = Some((FastOp::Bp4Exact(head_bp4), embed_f16_q4, head_bp4_bytes, "bp4h"));
    let mut cur_head_tag = "q8h";
    let mut cur_head_bytes = head_q8_bytes;

    println!(
        "{:<26} {:>7} {:>6} {:>5} {:>7} {:>7} {:>8} {:>7} {:>6} {:>6} {:>5} | Mix(b4/b3/b2/lr)",
        "Config", "TotMiB", "TotBPW", "L_BPW", "1T_tps", "4T_tps", "PPL", "KL_Div", "Top1%", "Top5%", "Prb"
    );
    println!("{}", "-".repeat(122));

    let mut results = Vec::new();
    let cand_names = ["b4_gptq", "b3_bal_gptq", "b2_bal_gptq", "svdllm_q4"];
    for pass in 0..2 {
        if pass == 1 {
            let (mut nop, mut nemb, nb, ntag) = alt_head.take().unwrap();
            std::mem::swap(&mut work_model.lm_head, &mut nop);
            std::mem::swap(&mut work_model.embed_f16, &mut nemb);
            cur_head_tag = ntag;
            cur_head_bytes = nb;
        }
        for &(t_lbpw, ref target_plan, l_bytes) in &snaps {
            for l in 0..nl {
                for p in 0..7 {
                    let tidx = l * 7 + p;
                    if cur_choice[tidx] != target_plan[tidx] {
                        let old_c = cur_choice[tidx];
                        let new_c = target_plan[tidx];
                        let mut new_op = cands[tidx][new_c].take().unwrap();
                        std::mem::swap(layer_op_mut(&mut work_model.layers[l], p), &mut new_op);
                        cands[tidx][old_c] = Some(new_op);
                        cur_choice[tidx] = new_c;
                    }
                }
            }
            let tot_bytes = norm_bytes + cur_head_bytes + l_bytes;
            work_model.total_weight_bytes = tot_bytes;
            let label = format!("stair_l{:.0}_{}", t_lbpw * 100.0, cur_head_tag);
            let mut counts = [0usize; 4];
            for &c in target_plan { counts[c] += 1; }

            let qrep = work_model.eval_quality(&label, &ref_cache, 4, true)?;
            let _ = work_model.bench_fixed_decode(prompt, 4, 1)?;
            let (_, _, dec_1t) = work_model.bench_fixed_decode(prompt, 40, 1)?;
            let _ = work_model.bench_fixed_decode(prompt, 4, 4)?;
            let (ttft_4t, pref_4t, dec_4t) = work_model.bench_fixed_decode(prompt, 40, 4)?;

            let tot_mib = tot_bytes as f64 / 1048576.0;
            let tot_bpw = (tot_bytes * 8) as f64 / total_params;
            let l_bpw = (l_bytes * 8) as f64 / layer_params;

            println!(
                "{:<26} {:>6.2}M {:>6.2} {:>5.2} {:>7.1} {:>7.1} {:>8.3} {:>7.4} {:>5.1}% {:>5.1}% {:>2}/{} | {}/{}/{}/{}",
                label, tot_mib, tot_bpw, l_bpw, dec_1t, dec_4t, qrep.heldout_ppl, qrep.mean_kl_div,
                qrep.top1_agree_pct, qrep.top5_agree_pct, qrep.probes_passed, qrep.probes_total,
                counts[0], counts[1], counts[2], counts[3]
            );
            let tensor_map: Vec<String> = target_plan.iter().map(|&c| cand_names[c].to_string()).collect();
            results.push(serde_json::json!({
                "label": label, "head_kind": cur_head_tag, "layer_bytes": l_bytes, "layer_bpw": l_bpw,
                "total_bytes": tot_bytes, "total_mib": tot_mib, "total_bpw": tot_bpw,
                "counts": { "b4_gptq": counts[0], "b3_bal_gptq": counts[1], "b2_bal_gptq": counts[2], "svdllm_q4": counts[3] },
                "tensor_map": tensor_map,
                "decode_1t_tps": dec_1t, "decode_4t_tps": dec_4t, "prefill_4t_tps": pref_4t, "ttft_4t_ms": ttft_4t,
                "quality": qrep,
            }));
        }
    }

    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn run_track_g_unconv(out: PathBuf) -> Result<()> {
    println!("=== Phase 2 Track G: Unconventional Math (Kronecker, L1i-Safe Tiny Operator, Granite-3.1-1B-MoE Subspaces & Shared-LUT) ===");
    let st_smol = SafetensorsModel::open_hf("HuggingFaceTB/SmolLM2-135M-Instruct")?;

    // G2: Van Loan Nearest Kronecker Product on real SmolLM2 matrices
    println!("\n--- G2: Van Loan Nearest Kronecker Product (W ≈ sum_{{k=1}}^K A_k ⊗ B_k) ---");
    let kron_targets = [
        ("L0.q_proj", "model.layers.0.self_attn.q_proj.weight", 18usize, 18usize),
        ("L15.gate_proj", "model.layers.15.mlp.gate_proj.weight", 32, 18),
        ("L15.down_proj", "model.layers.15.mlp.down_proj.weight", 18, 32),
    ];
    let mut kron_results = Vec::new();
    for (tag, key, m1, n1) in kron_targets {
        let mut m = st_smol.load_matrix_2d(key)?;
        m.name = tag.to_string();
        for &k in &[1usize, 4, 16, 32] {
            let kr = analyze_kronecker(&m, m1, n1, k);
            println!(
                "  {:<15} A=({},{}) B=({},{}) K={:>2}: energy={:>5.2}% | res_rel_l2={:.4} | params={}/{} ({:.1}%)",
                tag, kr.shape_a.0, kr.shape_a.1, kr.shape_b.0, kr.shape_b.1, k,
                kr.energy_captured_pct, kr.residual_rel_l2, kr.kron_params, kr.orig_params,
                100.0 * kr.kron_params as f64 / kr.orig_params as f64
            );
            kron_results.push(kr);
        }
    }

    // G3: L1i-safe tiny compiled operator (rank-8 FP32 basis < 16 KiB) + 3-bit BalancedOdd residual vs pure 3-bit / 4-bit!
    println!("\n--- G3: L1i-Safe Tiny Operator (rank-8) + 3-bit Residual vs Pure Bitplane ---");
    let mut g3_results = Vec::new();
    for (tag, key) in [
        ("L0.k_proj", "model.layers.0.self_attn.k_proj.weight"),
        ("L15.gate_proj", "model.layers.15.mlp.gate_proj.weight"),
    ] {
        let m = st_smol.load_matrix_2d(key)?;
        let (a_r8, b_r8) = model_compiler::exp_d_factor::randomized_svd_factors(&m, 8);
        // Subtract rank-8 approximation to form residual
        let mut res = m.data.clone();
        for r in 0..m.rows {
            for c in 0..m.cols {
                let mut acc = 0.0f32;
                for k in 0..a_r8.cols {
                    acc += a_r8.data[r * a_r8.cols + k] * b_r8.data[k * m.cols + c];
                }
                res[r * m.cols + c] -= acc;
            }
        }
        let res_m = MatrixF32 {
            name: format!("{tag}_res"),
            model_id: m.model_id.clone(),
            rows: m.rows,
            cols: m.cols,
            data: res,
            sha256: String::new(),
        };
        let (cb3_pure, _) = quantize_gptq_bitplane(&m, 3, BitplaneGrid::BalancedOdd, None, None, 0.0);
        let (cb3_res, _) = quantize_gptq_bitplane(&res_m, 3, BitplaneGrid::BalancedOdd, None, None, 0.0);
        let (cb4_pure, _) = quantize_gptq_bitplane(&m, 4, BitplaneGrid::TwosComplement, None, None, 0.0);

        // Test accuracy & 1T speed on 200 matvecs
        let x: Vec<f32> = (0..m.cols).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect();
        let mut y_ref = vec![0.0f32; m.rows];
        model_runtime::baselines::matvec_f32_avx2(&m, &x, &mut y_ref, false);

        let mut act = PreparedAct::new(m.cols);
        act.prepare_q8(&x);
        act.ensure_i16_lut();

        let op3_pure = FastOp::CalibBp(cb3_pure);
        let op3_res = FastOp::CalibBp(cb3_res);
        let op4_pure = FastOp::CalibBp(cb4_pure);

        let mut y3 = vec![0.0f32; m.rows];
        let mut y3_hyb = vec![0.0f32; m.rows];
        let mut y4 = vec![0.0f32; m.rows];
        let mut h8 = vec![0.0f32; a_r8.cols];

        op3_pure.matvec_prepared(&x, &act, &mut y3, 1);
        op4_pure.matvec_prepared(&x, &act, &mut y4, 1);

        let run_hyb = |y: &mut [f32], h: &mut [f32]| {
            op3_res.matvec_prepared(&x, &act, y, 1);
            for k in 0..a_r8.cols {
                let mut s = 0.0f32;
                let brow = &b_r8.data[k * m.cols..(k + 1) * m.cols];
                for c in 0..m.cols { s += brow[c] * x[c]; }
                h[k] = s;
            }
            for r in 0..m.rows {
                let arow = &a_r8.data[r * a_r8.cols..(r + 1) * a_r8.cols];
                let mut s = 0.0f32;
                for k in 0..a_r8.cols { s += arow[k] * h[k]; }
                y[r] += s;
            }
        };
        run_hyb(&mut y3_hyb, &mut h8);

        let t0 = Instant::now();
        for _ in 0..400 { op3_pure.matvec_prepared(&x, &act, &mut y3, 1); }
        let us_b3 = t0.elapsed().as_secs_f64() * 1e6 / 400.0;

        let t1 = Instant::now();
        for _ in 0..400 { run_hyb(&mut y3_hyb, &mut h8); }
        let us_hyb = t1.elapsed().as_secs_f64() * 1e6 / 400.0;

        let t2 = Instant::now();
        for _ in 0..400 { op4_pure.matvec_prepared(&x, &act, &mut y4, 1); }
        let us_b4 = t2.elapsed().as_secs_f64() * 1e6 / 400.0;

        let e3 = model_compiler::weights::compute_error(&y_ref, &y3).rel_l2;
        let eh = model_compiler::weights::compute_error(&y_ref, &y3_hyb).rel_l2;
        let e4 = model_compiler::weights::compute_error(&y_ref, &y4).rel_l2;
        let tiny_op_bytes = (a_r8.data.len() + b_r8.data.len()) * 2; // f16 storage
        println!(
            "  {:<15} | b3_pure: rel_l2={:.4} ({:.1}us, {}B) | tiny_r8+b3: rel_l2={:.4} ({:.1}us, {}B, op={}B) | b4_pure: rel_l2={:.4} ({:.1}us, {}B)",
            tag, e3, us_b3, op3_pure.bytes(), eh, us_hyb, op3_res.bytes() + tiny_op_bytes, tiny_op_bytes, e4, us_b4, op4_pure.bytes()
        );
        g3_results.push(serde_json::json!({
            "matrix": tag,
            "b3_pure_rel_l2": e3, "b3_pure_us": us_b3, "b3_pure_bytes": op3_pure.bytes(),
            "tiny_r8_plus_b3_rel_l2": eh, "tiny_r8_plus_b3_us": us_hyb, "tiny_r8_plus_b3_bytes": op3_res.bytes() + tiny_op_bytes, "tiny_op_bytes": tiny_op_bytes,
            "b4_pure_rel_l2": e4, "b4_pure_us": us_b4, "b4_pure_bytes": op4_pure.bytes(),
        }));
    }

    // G4: Granite-3.1-1B-A400M-Instruct MoE (32 experts x [1024, 1024]) — Subspaces + 8-Active-Expert Shared-Input LUT Reuse!
    println!("\n--- G4: Granite-3.1-1B-MoE (32 Experts x 1024x1024): Subspace Analysis & 8-Active-Expert Shared-LUT Dispatch ---");
    let st_moe = SafetensorsModel::open_hf("ibm-granite/granite-3.1-1b-a400m-instruct")?;
    let experts: Vec<MatrixF32> = (0..32)
        .map(|i| st_moe.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", i))
        .collect::<Result<_>>()?;
    let moe_sub = analyze_moe_subspaces(&experts);
    println!(
        "  32 Experts [1024x1024]: mean_var={:.2}% | K4_cluster={:.2}% | K8_cluster={:.2}% | shared_subspace_r256={:.2}% | r512={:.2}% | max_cos={:.4} mean_|cos|={:.4}",
        moe_sub.single_mean_var_explained_pct,
        moe_sub.cluster4_var_explained_pct,
        moe_sub.cluster8_var_explained_pct,
        moe_sub.shared_subspace_r256_var_explained_pct,
        moe_sub.shared_subspace_r512_var_explained_pct,
        moe_sub.pairwise_expert_max_cosine,
        moe_sub.pairwise_expert_mean_abs_cosine,
    );

    // Also run Kronecker on Granite expert 0!
    let kr_moe = analyze_kronecker(&experts[0], 32, 32, 16);
    println!(
        "  Granite Expert 0 Kronecker (32x32 ⊗ 32x32, K=16): energy={:.2}% | res_rel_l2={:.4}",
        kr_moe.energy_captured_pct, kr_moe.residual_rel_l2
    );

    // Benchmark 8-active-expert (Granite top_k=8) token dispatch:
    // Independent 8x Q4_0 vs 1x Shared PreparedAct LUT reused across all 8 active experts (BP4_Exact & BP3_Bal)!
    let active_q4: Vec<FastOp> = (0..8).map(|e| FastOp::Q4(Q4Interleaved::from_q4(&quantize_q4_mse(&experts[e])))).collect();
    let active_bp4: Vec<FastOp> = (0..8).map(|e| FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&quantize_q4_mse(&experts[e])))).collect();
    let active_bp3: Vec<FastOp> = (0..8).map(|e| {
        let (cb, _) = quantize_gptq_bitplane(&experts[e], 3, BitplaneGrid::BalancedOdd, None, None, 0.0);
        FastOp::CalibBp(cb)
    }).collect();

    let x_moe: Vec<f32> = (0..1024).map(|i| ((i as f32 * 0.13).cos()) * 0.4).collect();
    let mut y_moe = vec![0.0f32; 1024];
    let mut act_moe = PreparedAct::new(1024);

    let mut moe_dispatch = Vec::new();
    for &threads in &[1usize, 4] {
        let mut run_bench = |ops: &[FastOp], shared_lut: bool, needs_i16: bool| -> f64 {
            let iters = if threads == 1 { 40 } else { 80 };
            let mut do_run = || {
                let t0 = Instant::now();
                for _ in 0..iters {
                    if shared_lut {
                        act_moe.prepare_q8(&x_moe);
                        if needs_i16 { act_moe.ensure_i16_lut(); }
                        for op in ops {
                            op.matvec_prepared(&x_moe, &act_moe, &mut y_moe, threads);
                        }
                    } else {
                        for op in ops {
                            act_moe.prepare_q8(&x_moe);
                            op.matvec_prepared(&x_moe, &act_moe, &mut y_moe, threads);
                        }
                    }
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            if threads <= 1 {
                do_run()
            } else {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(do_run)
            }
        };

        let us_q4_ind = run_bench(&active_q4, false, false);
        let us_q4_sh = run_bench(&active_q4, true, false);
        let us_bp4_sh = run_bench(&active_bp4, true, true);
        let us_bp3_sh = run_bench(&active_bp3, true, true);
        println!(
            "  8-Active-Expert Dispatch ({threads}T): Q4_ind={:.0}us | Q4_sharedQ8={:.0}us | BP4_sharedLUT={:.0}us ({:.2}x) | BP3_sharedLUT={:.0}us ({:.2}x)",
            us_q4_ind, us_q4_sh, us_bp4_sh, us_q4_ind / us_bp4_sh, us_bp3_sh, us_q4_ind / us_bp3_sh
        );
        moe_dispatch.push(serde_json::json!({
            "threads": threads,
            "q4_independent_us": us_q4_ind,
            "q4_shared_q8_us": us_q4_sh,
            "bp4_shared_lut_us": us_bp4_sh,
            "bp4_speedup_vs_q4": us_q4_ind / us_bp4_sh,
            "bp3_shared_lut_us": us_bp3_sh,
            "bp3_speedup_vs_q4": us_q4_ind / us_bp3_sh,
            "bp4_bytes_8exp": active_bp4.iter().map(|o| o.bytes()).sum::<usize>(),
            "bp3_bytes_8exp": active_bp3.iter().map(|o| o.bytes()).sum::<usize>(),
        }));
    }

    let report = serde_json::json!({
        "g2_kronecker": kron_results,
        "g2_granite_expert0_kronecker": kr_moe,
        "g3_l1i_tiny_op_plus_residual": g3_results,
        "g4_granite_moe_subspaces": moe_sub,
        "g4_granite_8expert_shared_lut": moe_dispatch,
    });
    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn load_hf_arch(repo: &str) -> Result<(ModelArchMeta, PathBuf, SafetensorsModel, Vec<u8>)> {
    let snap = find_hf_snapshot(repo)?;
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json"))?)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let arch = ModelArchMeta {
        model_id: repo.to_string(),
        source_sha256: String::new(),
        hidden_size: cfg["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: cfg["num_hidden_layers"].as_u64().unwrap() as usize,
        num_attention_heads: cfg["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10000.0),
        tie_word_embeddings: cfg["tie_word_embeddings"].as_bool().unwrap_or(true),
        bos_token_id: cfg["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };
    Ok((arch, snap, st, tok_bytes))
}

fn build_fast_from_hf(
    st: &SafetensorsModel,
    arch: &ModelArchMeta,
    tok: Tokenizer,
    has_qkv_bias: bool,
    mode: &str,
) -> Result<FastLlamaModel> {
    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let lm_m = if arch.tie_word_embeddings {
        None
    } else {
        Some(st.load_matrix_2d("lm_head.weight")?)
    };
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let mut total_bytes = final_norm.len() * 4;

    let head_src = lm_m.as_ref().unwrap_or(&embed_m);
    let (embed_f16, lm_head) = match mode {
        "q4_mse_fused" => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let h_op = if arch.tie_word_embeddings {
                FastOp::Q4(Q4Interleaved::from_q4(&q4))
            } else {
                total_bytes += q4.packed_bytes();
                FastOp::Q4(Q4Interleaved::from_q4(&quantize_q4_mse(head_src)))
            };
            total_bytes += h_op.bytes();
            (dq, h_op)
        }
        "bp4_exact_fused" => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let h_op = if arch.tie_word_embeddings {
                FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&q4))
            } else {
                total_bytes += q4.packed_bytes();
                FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&quantize_q4_mse(head_src)))
            };
            total_bytes += h_op.bytes();
            (dq, h_op)
        }
        "bp3_bal_fused" => {
            let q4 = quantize_q4_mse(&embed_m);
            let dq: Vec<f16> = q4.dequantize().into_iter().map(f16::from_f32).collect();
            let h_op = if arch.tie_word_embeddings {
                FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&q4))
            } else {
                total_bytes += q4.packed_bytes();
                FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&quantize_q4_mse(head_src)))
            };
            total_bytes += h_op.bytes();
            (dq, h_op)
        }
        _ => unreachable!(),
    };

    let make_op = |name: &str, prefer_bp: bool| -> Result<FastOp> {
        let m = st.load_matrix_2d(name)?;
        Ok(match mode {
            "q4_mse_fused" => FastOp::Q4(Q4Interleaved::from_q4(&quantize_q4_mse(&m))),
            "bp4_exact_fused" => {
                let q4 = quantize_q4_mse(&m);
                if prefer_bp || m.rows >= m.cols {
                    FastOp::Bp4Exact(BitplaneMatrix::compile_exact_q4(&q4))
                } else {
                    FastOp::Q4(Q4Interleaved::from_q4(&q4))
                }
            }
            "bp3_bal_fused" => {
                let (cb, _) = quantize_gptq_bitplane(&m, 3, BitplaneGrid::BalancedOdd, None, None, 0.0);
                FastOp::CalibBp(cb)
            }
            _ => unreachable!(),
        })
    };

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        let in_n = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let po_n = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        total_bytes += (in_n.len() + po_n.len()) * 4;
        let q_proj = make_op(&format!("model.layers.{l}.self_attn.q_proj.weight"), true)?;
        let k_proj = make_op(&format!("model.layers.{l}.self_attn.k_proj.weight"), false)?;
        let v_proj = make_op(&format!("model.layers.{l}.self_attn.v_proj.weight"), false)?;
        let o_proj = make_op(&format!("model.layers.{l}.self_attn.o_proj.weight"), true)?;
        let gate_proj = make_op(&format!("model.layers.{l}.mlp.gate_proj.weight"), true)?;
        let up_proj = make_op(&format!("model.layers.{l}.mlp.up_proj.weight"), true)?;
        let down_proj = make_op(&format!("model.layers.{l}.mlp.down_proj.weight"), false)?;
        let q_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None };
        let k_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None };
        let v_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None };
        total_bytes += q_proj.bytes() + k_proj.bytes() + v_proj.bytes() + o_proj.bytes()
            + gate_proj.bytes() + up_proj.bytes() + down_proj.bytes();
        layers.push(FastLayer {
            input_norm: in_n,
            post_norm: po_n,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            q_bias,
            k_bias,
            v_bias,
            down_online_hadamard: false,
            down_hadamard_signs: None,
        });
    }
    let (rope_cos, rope_sin) = precompute_rope(arch, 1024);
    Ok(FastLlamaModel {
        arch: arch.clone(),
        embed_f16,
        layers,
        final_norm,
        lm_head,
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos: 1024,
        total_weight_bytes: total_bytes,
        residual_rot: None,
    })
}

fn eval_heldout_ppl_standalone(model: &FastLlamaModel, threads: usize) -> Result<f64> {
    let mut total_nll = 0.0f64;
    let mut total_tok = 0usize;
    let mut ws = DecodeWorkspace::new(&model.arch, 256);
    for (_, text) in model_compiler::calib::heldout_ppl_passages() {
        let enc = model.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = enc.get_ids();
        let mut kv = KvCache::new(&model.arch);
        for pos in 0..(ids.len() - 1) {
            model.forward_token(ids[pos], pos, &mut kv, &mut ws, threads);
            let logits = &ws.logits;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum = 0.0f64;
            for &v in logits { sum += ((v as f64) - max_l).exp(); }
            let lse = max_l + sum.ln();
            total_nll += lse - logits[ids[pos + 1] as usize] as f64;
            total_tok += 1;
        }
    }
    Ok((total_nll / total_tok as f64).exp())
}

fn run_track_scale(out: PathBuf) -> Result<()> {
    println!("=== Phase 2 §16 Scaling Validation: SmolLM2-360M-Instruct & Qwen2.5-1.5B-Instruct (DRAM-Bandwidth Regime) ===");
    let prompt = "Explain how photosynthesis works in two clear sentences:";
    let mut rows = Vec::new();

    // 1. SmolLM2-360M-Instruct (361.8M params, 32L, hidden=960, inter=2560, tied — ~195 MiB Q4 >> 8 MiB L3!)
    {
        let repo = "HuggingFaceTB/SmolLM2-360M-Instruct";
        let (arch, _, st, tok_bytes) = load_hf_arch(repo)?;
        println!("\n--- Model 1: {repo} ({}L, h={}, inter={}, tied={}) ---", arch.num_hidden_layers, arch.hidden_size, arch.intermediate_size, arch.tie_word_embeddings);
        let params = 361_821_120.0f64;

        // Also benchmark Tied-Head QuaRot + 3.5-bit BalancedOdd GPTQ on SmolLM2-360M!
        for mode in ["q4_mse_fused", "bp4_exact_fused", "bp3_bal_fused"] {
            let t0 = Instant::now();
            let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
            let model = build_fast_from_hf(&st, &arch, tok, false, mode)?;
            let comp_s = t0.elapsed().as_secs_f64();
            let ppl = eval_heldout_ppl_standalone(&model, 4)?;
            let _ = model.generate_with_threads(prompt, 4, 1)?;
            let (_, _, _, _, dec_1t) = model.generate_with_threads(prompt, 24, 1)?;
            let _ = model.generate_with_threads(prompt, 4, 4)?;
            let (gen_text, _, ttft_4t, pref_4t, dec_4t) = model.generate_with_threads(prompt, 24, 4)?;
            let mib = model.total_weight_bytes as f64 / 1048576.0;
            let bpw = (model.total_weight_bytes * 8) as f64 / params;
            let eff_bw_gbs = (model.total_weight_bytes as f64 * dec_4t) / 1e9;
            println!(
                "  {:<24} {:>6.1}M ({:.2} bpw) | 1T={:>5.1} t/s | 4T={:>5.1} t/s (BW={:.1} GB/s) | TTFT={:>5.0}ms | PPL={:.3}",
                mode, mib, bpw, dec_1t, dec_4t, eff_bw_gbs, ttft_4t, ppl
            );
            rows.push(serde_json::json!({
                "model": repo, "mode": mode, "weight_bytes": model.total_weight_bytes, "weight_mib": mib, "eff_bpw": bpw,
                "compile_s": comp_s, "decode_1t_tps": dec_1t, "decode_4t_tps": dec_4t, "prefill_4t_tps": pref_4t,
                "ttft_4t_ms": ttft_4t, "eff_dram_bw_gbs": eff_bw_gbs, "heldout_ppl": ppl,
                "sample": gen_text.replace('\n', " "),
            }));
        }

        // Tied-Head QuaRot + 3-bit BalancedOdd GPTQ on SmolLM2-360M!
        let t_qr = Instant::now();
        let mut qr360 = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
        qr360.apply_quarot_tied(true, 0x90A7_0360)?;
        let tok_c = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let hess360 = collect_model_hessians(&qr360, &arch, &tok_c, 64)?;
        let u360 = PrecomputedU::from_hessians(&hess360, 0.05);
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let model = compile_transformed_model(
            &qr360,
            &arch,
            tok,
            Some(&u360),
            QuantSpec::Bitplane { bits: 3, grid: BitplaneGrid::BalancedOdd, use_gptq: true, sparse_frac: 0.0, q8_head: false },
        )?;
        let comp_s = t_qr.elapsed().as_secs_f64();
        let ppl = eval_heldout_ppl_standalone(&model, 4)?;
        let _ = model.generate_with_threads(prompt, 4, 1)?;
        let (_, _, _, _, dec_1t) = model.generate_with_threads(prompt, 24, 1)?;
        let _ = model.generate_with_threads(prompt, 4, 4)?;
        let (gen_text, _, ttft_4t, pref_4t, dec_4t) = model.generate_with_threads(prompt, 24, 4)?;
        let mib = model.total_weight_bytes as f64 / 1048576.0;
        let bpw = (model.total_weight_bytes * 8) as f64 / params;
        let eff_bw_gbs = (model.total_weight_bytes as f64 * dec_4t) / 1e9;
        println!(
            "  {:<24} {:>6.1}M ({:.2} bpw) | 1T={:>5.1} t/s | 4T={:>5.1} t/s (BW={:.1} GB/s) | TTFT={:>5.0}ms | PPL={:.3} (compile={:.1}s)",
            "b3_bal_gptq_tiedqr", mib, bpw, dec_1t, dec_4t, eff_bw_gbs, ttft_4t, ppl, comp_s
        );
        rows.push(serde_json::json!({
            "model": repo, "mode": "b3_bal_gptq_tiedqr", "weight_bytes": model.total_weight_bytes, "weight_mib": mib, "eff_bpw": bpw,
            "compile_s": comp_s, "decode_1t_tps": dec_1t, "decode_4t_tps": dec_4t, "prefill_4t_tps": pref_4t,
            "ttft_4t_ms": ttft_4t, "eff_dram_bw_gbs": eff_bw_gbs, "heldout_ppl": ppl,
            "sample": gen_text.replace('\n', " "),
        }));
    }

    // 2. Qwen2.5-1.5B-Instruct (1.54B params, 28L, hidden=1536, inter=8960, QKV biases — ~860 MiB Q4 >> 8 MiB L3!)
    {
        let repo = "Qwen/Qwen2.5-1.5B-Instruct";
        let (arch, _, st, tok_bytes) = load_hf_arch(repo)?;
        println!("\n--- Model 2: {repo} ({}L, h={}, inter={}, tied={}) ---", arch.num_hidden_layers, arch.hidden_size, arch.intermediate_size, arch.tie_word_embeddings);
        let params = 1_543_714_304.0f64;

        for mode in ["q4_mse_fused", "bp4_exact_fused", "bp3_bal_fused"] {
            let t0 = Instant::now();
            let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
            let model = build_fast_from_hf(&st, &arch, tok, true, mode)?;
            let comp_s = t0.elapsed().as_secs_f64();
            let ppl = eval_heldout_ppl_standalone(&model, 4)?;
            let _ = model.generate_with_threads(prompt, 3, 1)?;
            let (_, _, _, _, dec_1t) = model.generate_with_threads(prompt, 16, 1)?;
            let _ = model.generate_with_threads(prompt, 3, 4)?;
            let (gen_text, _, ttft_4t, pref_4t, dec_4t) = model.generate_with_threads(prompt, 16, 4)?;
            let mib = model.total_weight_bytes as f64 / 1048576.0;
            let bpw = (model.total_weight_bytes * 8) as f64 / params;
            let eff_bw_gbs = (model.total_weight_bytes as f64 * dec_4t) / 1e9;
            println!(
                "  {:<24} {:>6.1}M ({:.2} bpw) | 1T={:>5.1} t/s | 4T={:>5.1} t/s (BW={:.1} GB/s) | TTFT={:>5.0}ms | PPL={:.3}",
                mode, mib, bpw, dec_1t, dec_4t, eff_bw_gbs, ttft_4t, ppl
            );
            rows.push(serde_json::json!({
                "model": repo, "mode": mode, "weight_bytes": model.total_weight_bytes, "weight_mib": mib, "eff_bpw": bpw,
                "compile_s": comp_s, "decode_1t_tps": dec_1t, "decode_4t_tps": dec_4t, "prefill_4t_tps": pref_4t,
                "ttft_4t_ms": ttft_4t, "eff_dram_bw_gbs": eff_bw_gbs, "heldout_ppl": ppl,
                "sample": gen_text.replace('\n', " "),
            }));
        }
    }

    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&rows)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Audit { out } => run_audit(out),
        Cmd::TrackDMt { out } => run_track_d_mt(out),
        Cmd::TrackBA { out } => run_track_b_a(out),
        Cmd::TrackCMixed { out, sens_out } => run_track_c_mixed(out, sens_out),
        Cmd::TrackCStaircase { sens_in, out } => run_track_c_staircase(sens_in, out),
        Cmd::TrackGUnconv { out } => run_track_g_unconv(out),
        Cmd::TrackScale { out } => run_track_scale(out),
    }
}
