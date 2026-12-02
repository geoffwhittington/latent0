//! Phase 3 Competitive Model Compilation & Autonomous Representation Discovery CLI (`phase3`).

use anyhow::Result;
use clap::{Parser, Subcommand};
use half::f16;
use model_compiler::basis::{FastResidualRotation, TransformedLayer};
use model_compiler::bp_group::{BlockHinv, GroupBitplaneMatrix, Vq2x4I16};
use model_compiler::format::ModelArchMeta;
use model_compiler::gguf_export::{GgufExportMode, export_hf_to_gguf};
use model_compiler::gptq::BitplaneGrid;
use model_compiler::latent_v3::{V3WeightMode, bundle_v3_standalone_executable, compile_hf_to_latent_v3};
use model_compiler::quant_ext::quantize_q4_mse;
use model_compiler::weights::{MatrixF32, SafetensorsModel, find_hf_snapshot};
use model_runtime::bp_group_exec::{GroupPreparedAct, SpinOp, exec_group_bp_pool};
use model_runtime::calib_runner::stream_calibrate_model;
use model_runtime::fast_kernels::PreparedAct;
use model_runtime::llm::{KvCache, process_rss_bytes};
use model_runtime::roofline::run_full_roofline;
use model_runtime::spin_llm::{SpinLayer, SpinLlamaModel, SpinWorkspace, precompute_spin_rope};
use model_runtime::spin_pool::{FastSpinPool, Q4Repack4x32};
use model_runtime::stream_exec::{StreamMode, run_streaming_v3};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(name = "phase3", about = "Latent0 Phase 3 Competitive Compilation & Representation Discovery")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Track C: Measure L1/L2/L3/DRAM/STREAM/NVMe bandwidth & autoregressive decode roofline
    Roofline {
        #[arg(long, default_value = "results/p3_roofline.json")]
        out: PathBuf,
    },
    /// Track A: Export any local HF Llama/Qwen2 checkpoint to GGUF v3 (F16 or bit-identical Q4_0_MSE)
    ExportGguf {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "f16")]
        mode: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Track A & I: Benchmark Phase 3 SpinLlamaModel (FastSpinPool + Q4Repack4x32 + GroupBp B=64/128 + Batched Prefill)
    BenchSpin {
        #[arg(long)]
        model: String,
        /// q4_repack | bp4_g64 | bp3_g64 | bp3_g128 | bp2_g64 | vq_i16_g64
        #[arg(long, default_value = "q4_repack")]
        mode: String,
        #[arg(long, default_value = "1,2,4,8")]
        threads: String,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = false)]
        skip_ppl: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Tracks B, D, E, F: Calibrated Sub-3-Bit & B=64/128 QuaRot+GPTQ+SpQR+Staircase + Compile-Time Curve
    /// Uses streaming layer-by-layer Hadamard-Block-GPTQ (`< 2 GiB` RAM on 1.5B, `< 4 GiB` RAM on 7B!).
    TrackSub3Bit {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value_t = false)]
        fast_7b: bool,
        #[arg(long, default_value = "results/p3_sub3bit_qwen15b.json")]
        out: PathBuf,
    },
    /// Tracks G1, G2, G6 & J: MSB-First Progressive Bitplanes + Exact Shared-Weight Self-Speculative Decoding
    /// + Activation Block Skipping + Post-QuaRot Information-Theoretic Entropy Analysis
    TrackSpecProg {
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-360M-Instruct")]
        model: String,
        #[arg(long, default_value = "results/p3_spec_prog.json")]
        out: PathBuf,
    },
    /// Track H: First-Class MoE Compilation (Granite-3.1-1B-MoE 32E + DeepSeek-V2-Lite 64E, top_k=1..8)
    TrackMoe {
        #[arg(long, default_value = "results/p3_moe.json")]
        out: PathBuf,
    },
    /// User Request + Track L: Compile `.latent` v3 (4 KiB page-aligned chunks) + optional standalone binary
    /// and benchmark ALL 5 larger-than-RAM streaming strategies (Resident, MmapEvict, PreadRing, ZstdRing, Hybrid)!
    TrackStreamV3 {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// q4_repack | q4_repack_fast | bp3_g64 | bp3_g128 | bp4_g64
        #[arg(long, default_value = "bp3_g64")]
        mode: String,
        #[arg(long, default_value = "artifacts/stream-test.v3.latent")]
        pkg_out: PathBuf,
        #[arg(long)]
        bundle_exe: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        zstd_level: i32,
        #[arg(long)]
        max_layers: Option<usize>,
        #[arg(long, default_value_t = false)]
        compile_only: bool,
        #[arg(long, default_value = "results/p3_stream_v3.json")]
        out: PathBuf,
    },
}

pub fn load_hf_arch(repo: &str) -> Result<(ModelArchMeta, PathBuf, SafetensorsModel, Vec<u8>, bool)> {
    let snap = find_hf_snapshot(repo)?;
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json"))?)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let model_type = cfg["model_type"].as_str().unwrap_or("llama");
    let has_qkv_bias = model_type == "qwen2";
    let arch = ModelArchMeta {
        model_id: repo.to_string(),
        source_sha256: st.file_sha256(),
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
    Ok((arch, snap, st, tok_bytes, has_qkv_bias))
}

fn build_spin_model_uncalibrated(
    st: &SafetensorsModel,
    arch: &ModelArchMeta,
    tok: Tokenizer,
    has_qkv_bias: bool,
    mode: &str,
) -> Result<SpinLlamaModel> {
    let group_size = match mode {
        "bp3_g128" | "bp3_g128_interleaved" | "bp2_g128" => 128,
        "bp4_g64" | "bp3_g64" | "bp3_g64_interleaved" | "bp2_g64" | "vq_i16_g64" => 64,
        _ => 32,
    };

    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let q4_emb = quantize_q4_mse(&embed_m);
    let embed_f16: Vec<f16> = q4_emb.dequantize().into_iter().map(f16::from_f32).collect();
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let mut total_bytes = final_norm.len() * 4;
    if !arch.tie_word_embeddings {
        total_bytes += q4_emb.packed_bytes();
    }
    let lm_head = if arch.tie_word_embeddings {
        let op = SpinOp::Q4Repack(Q4Repack4x32::from_q4(&q4_emb));
        total_bytes += op.bytes();
        op
    } else {
        let lm_m = st.load_matrix_2d("lm_head.weight")?;
        let op = SpinOp::Q4Repack(Q4Repack4x32::from_q4(&quantize_q4_mse(&lm_m)));
        total_bytes += op.bytes();
        op
    };
    drop(embed_m);
    drop(q4_emb);

    let make_op = |name: &str| -> Result<SpinOp> {
        let m = st.load_matrix_2d(name)?;
        Ok(match mode {
            "q4_repack" => SpinOp::Q4Repack(Q4Repack4x32::from_q4(&quantize_q4_mse(&m))),
            "bp4_g64" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 4, 64, BitplaneGrid::TwosComplement, None, None, 0.0)),
            "bp3_g64" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 3, 64, BitplaneGrid::BalancedOdd, None, None, 0.0)),
            "bp3_g64_interleaved" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 3, 64, BitplaneGrid::BalancedOdd, None, None, 0.0).into_interleaved()),
            "bp3_g128" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 3, 128, BitplaneGrid::BalancedOdd, None, None, 0.0)),
            "bp3_g128_interleaved" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 3, 128, BitplaneGrid::BalancedOdd, None, None, 0.0).into_interleaved()),
            "bp2_g64" => SpinOp::GroupBp(GroupBitplaneMatrix::compile(&m, 2, 64, BitplaneGrid::BalancedOdd, None, None, 0.0)),
            "vq_i16_g64" => SpinOp::VqI16(Vq2x4I16::compile(&m, 64, None, 8)),
            other => anyhow::bail!("unknown mode '{other}'"),
        })
    };

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        let in_n = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let po_n = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        total_bytes += (in_n.len() + po_n.len()) * 4;
        let q_proj = make_op(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let k_proj = make_op(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
        let v_proj = make_op(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
        let o_proj = make_op(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
        let gate_proj = make_op(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let up_proj = make_op(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let down_proj = make_op(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
        let q_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None };
        let k_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None };
        let v_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None };
        total_bytes += q_proj.bytes() + k_proj.bytes() + v_proj.bytes() + o_proj.bytes()
            + gate_proj.bytes() + up_proj.bytes() + down_proj.bytes();
        layers.push(SpinLayer {
            input_norm: in_n, post_norm: po_n,
            q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
            q_bias, k_bias, v_bias,
            down_online_hadamard: false, down_hadamard_signs: None,
        });
    }
    let (rope_cos, rope_sin) = precompute_spin_rope(arch, 2048);
    Ok(SpinLlamaModel {
        arch: arch.clone(),
        embed_f16,
        layers,
        final_norm,
        lm_head,
        tokenizer: tok,
        rope_cos,
        rope_sin,
        total_weight_bytes: total_bytes,
        group_size,
        residual_rot: None,
    })
}

fn stats(vals: &mut [f64]) -> (f64, f64, f64) {
    vals.sort_by(|a, b| a.total_cmp(b));
    let med = vals[vals.len() / 2];
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
    let p95 = vals[((vals.len() as f64 * 0.95).ceil() as usize).saturating_sub(1).min(vals.len() - 1)];
    (med, var.sqrt(), p95)
}

fn run_track_sub3bit(model_repo: String, fast_7b: bool, out: PathBuf) -> Result<()> {
    println!("=== Phase 3 Tracks B, D, E, F: Streaming Layer-by-Layer Calibrated Sub-3-Bit + B=64/128 QuaRot+GPTQ+SpQR+VQ_i16 ({model_repo}, fast_7b={fast_7b}) ===");
    let (arch, _, st, tok_bytes, has_bias) = load_hf_arch(&model_repo)?;
    let tok_calib = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let nl = arch.num_hidden_layers;

    // Prepare embed_f16 & Q4Repack4x32 lm_head ONCE (and immediately drop FP32 embeddings!)
    let emb_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let emb_q4 = quantize_q4_mse(&emb_m);
    let embed_f16: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let head_q4_repack = if arch.tie_word_embeddings {
        Q4Repack4x32::from_q4(&emb_q4)
    } else {
        let lm_m = st.load_matrix_2d("lm_head.weight")?;
        Q4Repack4x32::from_q4(&quantize_q4_mse(&lm_m))
    };
    let head_bytes = head_q4_repack.bytes() + if arch.tie_word_embeddings { 0 } else { emb_q4.packed_bytes() };
    drop(emb_m);
    drop(emb_q4);

    let (rope_cos, rope_sin) = precompute_spin_rope(&arch, 2048);
    let prompt = "Explain how modern computer memory hierarchies (L1, L2, L3 cache and DRAM) affect the performance of matrix-vector multiplication during autoregressive language model decoding in clear technical prose, covering cache lines, prefetching, SIMD vector registers, and bandwidth rooflines:";
    let prompt_ids: Vec<u32> = tok_calib.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().take(64).copied().collect();
    let pool4 = FastSpinPool::new(4);
    let pool1 = FastSpinPool::new(1);

    let head_dim = arch.hidden_size / arch.num_attention_heads;
    let kv_dim = arch.num_key_value_heads * head_dim;
    let layer_params = nl * (2 * arch.hidden_size * arch.hidden_size + 2 * kv_dim * arch.hidden_size + 3 * arch.intermediate_size * arch.hidden_size);
    let emb_params = arch.vocab_size * arch.hidden_size * if arch.tie_word_embeddings { 1 } else { 2 };
    let total_params = (layer_params + emb_params) as f64;

    #[derive(Clone, Copy)]
    enum Spec {
        Gbp { bits: usize, gs: usize, grid: BitplaneGrid, gptq: bool, sp: f64, interleaved: bool },
        Sub3Mixed { keep_3b_attn: bool, sp: f64, gs: usize },
        VqI16 { gs: usize },
    }
    let configs: Vec<(&str, Spec)> = if fast_7b {
        vec![
            ("bp3_g64_gptq_qr",             Spec::Gbp { bits: 3, gs: 64,  grid: BitplaneGrid::BalancedOdd, gptq: true, sp: 0.0,   interleaved: false }),
            ("sub3_mixed_285bpw_qr",        Spec::Sub3Mixed { keep_3b_attn: true, sp: 0.005, gs: 64 }),
        ]
    } else {
        vec![
            ("bp4_g64_rtn_qr",              Spec::Gbp { bits: 4, gs: 64,  grid: BitplaneGrid::TwosComplement, gptq: false, sp: 0.0,   interleaved: false }),
            ("bp4_g64_gptq_qr",             Spec::Gbp { bits: 4, gs: 64,  grid: BitplaneGrid::TwosComplement, gptq: true,  sp: 0.0,   interleaved: false }),
            ("bp3_g64_rtn_qr",              Spec::Gbp { bits: 3, gs: 64,  grid: BitplaneGrid::BalancedOdd,    gptq: false, sp: 0.0,   interleaved: false }),
            ("bp3_g64_gptq_qr",             Spec::Gbp { bits: 3, gs: 64,  grid: BitplaneGrid::BalancedOdd,    gptq: true,  sp: 0.0,   interleaved: false }),
            ("bp3_g64_interleaved_gptq_qr", Spec::Gbp { bits: 3, gs: 64,  grid: BitplaneGrid::BalancedOdd,    gptq: true,  sp: 0.0,   interleaved: true  }),
            ("bp3_g128_gptq_qr",            Spec::Gbp { bits: 3, gs: 128, grid: BitplaneGrid::BalancedOdd,    gptq: true,  sp: 0.0,   interleaved: false }),
            ("bp3_g64_gptq_sp05_qr",        Spec::Gbp { bits: 3, gs: 64,  grid: BitplaneGrid::BalancedOdd,    gptq: true,  sp: 0.005, interleaved: false }),
            ("sub3_mixed_285bpw_qr",        Spec::Sub3Mixed { keep_3b_attn: true,  sp: 0.005, gs: 64 }),
            ("sub3_mixed_265bpw_qr",        Spec::Sub3Mixed { keep_3b_attn: false, sp: 0.005, gs: 64 }),
            ("bp2_g64_gptq_sp1_qr",         Spec::Gbp { bits: 2, gs: 64,  grid: BitplaneGrid::BalancedOdd,    gptq: true,  sp: 0.01,  interleaved: false }),
            ("vq2x4_i16_g64_qr",            Spec::VqI16 { gs: 64 }),
        ]
    };

    let n_cfg = configs.len();
    let mut cfg_layers: Vec<Vec<SpinLayer>> = (0..n_cfg).map(|_| Vec::with_capacity(nl)).collect();
    let mut cfg_layer_bytes = vec![0usize; n_cfg];
    let mut cfg_quant_s = vec![0.0f64; n_cfg];
    let mut norm_bytes = final_norm.len() * 4;

    // ONE streaming pass over all `nl` layers -> peak RAM stays < 2 GiB (1.5B) / < 10 GiB (7B with 3 quantized configs)!
    let max_tok_dom = if arch.hidden_size >= 3000 { 24 } else if arch.hidden_size >= 1536 { 40 } else { 64 };
    let t_stream = Instant::now();
    let mut quant_total_s = 0.0f64;
    let (res_rot, total_calib_toks) = stream_calibrate_model(
        &st,
        &arch,
        &tok_calib,
        has_bias,
        Some(0x90A7_0315),
        true,
        max_tok_dom,
        0.05,
        |l, tl, attn_u, o_u, mlp_u, down_u, hds, _down_ma| {
            norm_bytes += (tl.input_norm.len() + tl.post_norm.len()) * 4;
            let mats = [&tl.q_proj, &tl.k_proj, &tl.v_proj, &tl.o_proj, &tl.gate_proj, &tl.up_proj, &tl.down_proj];
            let us: [&BlockHinv; 7] = [attn_u, attn_u, attn_u, o_u, mlp_u, mlp_u, down_u];
            for (ci, &(_label, spec)) in configs.iter().enumerate() {
                let tq = Instant::now();
                let mut ops = Vec::with_capacity(7);
                for p in 0..7 {
                    let op = match spec {
                        Spec::Gbp { bits, gs, grid, gptq, sp, interleaved } => {
                            let mut gbp = GroupBitplaneMatrix::compile_block_gptq(
                                mats[p], bits, gs, grid,
                                if gptq { Some(us[p]) } else { None },
                                Some(&hds[p]),
                                sp,
                            );
                            if interleaved { gbp = gbp.into_interleaved(); }
                            SpinOp::GroupBp(gbp)
                        }
                        Spec::Sub3Mixed { keep_3b_attn, sp, gs } => {
                            let is_edge = l < 3 || l >= nl - 2;
                            let is_prot = is_edge || (keep_3b_attn && (p <= 3 || p == 6)) || (!keep_3b_attn && (p == 2 || p == 3));
                            let (bits, s_f) = if is_prot { (3, 0.0) } else { (2, sp) };
                            SpinOp::GroupBp(GroupBitplaneMatrix::compile_block_gptq(
                                mats[p], bits, gs, BitplaneGrid::BalancedOdd,
                                Some(us[p]), Some(&hds[p]), s_f,
                            ))
                        }
                        Spec::VqI16 { gs } => {
                            SpinOp::VqI16(Vq2x4I16::compile(mats[p], gs, Some(&hds[p]), 6))
                        }
                    };
                    cfg_layer_bytes[ci] += op.bytes();
                    ops.push(op);
                }
                let dt = tq.elapsed().as_secs_f64();
                cfg_quant_s[ci] += dt;
                quant_total_s += dt;
                let mut it = ops.into_iter();
                cfg_layers[ci].push(SpinLayer {
                    input_norm: tl.input_norm.clone(), post_norm: tl.post_norm.clone(),
                    q_proj: it.next().unwrap(), k_proj: it.next().unwrap(), v_proj: it.next().unwrap(),
                    o_proj: it.next().unwrap(), gate_proj: it.next().unwrap(), up_proj: it.next().unwrap(),
                    down_proj: it.next().unwrap(),
                    q_bias: tl.q_bias.clone(), k_bias: tl.k_bias.clone(), v_bias: tl.v_bias.clone(),
                    down_online_hadamard: tl.down_online_hadamard,
                    down_hadamard_signs: tl.down_hadamard_signs.clone(),
                });
            }
            if (l + 1) % 7 == 0 || l + 1 == nl {
                eprintln!("  [stream-calib] layer {}/{nl} done ({:.1}s elapsed)", l + 1, t_stream.elapsed().as_secs_f64());
            }
            Ok(())
        },
    )?;
    let cal_and_qr_s = (t_stream.elapsed().as_secs_f64() - quant_total_s).max(0.1);
    println!("Streaming Tied-QuaRot + Hadamard-Block-GPTQ Calibration ({total_calib_toks} toks) base pass: {cal_and_qr_s:.1}s");

    println!(
        "\n{:<28} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>8}",
        "Config", "TotMiB", "TotBPW", "L_BPW", "1T_t/s", "4T_t/s", "PP64_4T", "PPL", "Comp_s"
    );
    println!("{}", "-".repeat(98));

    let mut results = Vec::new();
    for (ci, (label, spec)) in configs.into_iter().enumerate() {
        let gs = match spec {
            Spec::Gbp { gs, .. } | Spec::Sub3Mixed { gs, .. } | Spec::VqI16 { gs } => gs,
        };
        let layer_bytes = cfg_layer_bytes[ci];
        let tot_bytes = norm_bytes + head_bytes + layer_bytes;
        let q_s = cfg_quant_s[ci];
        let total_comp_s = q_s + match spec {
            Spec::Gbp { gptq: false, .. } => cal_and_qr_s * 0.25,
            _ => cal_and_qr_s,
        };
        let layers = std::mem::take(&mut cfg_layers[ci]);
        let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        let model = SpinLlamaModel {
            arch: arch.clone(),
            embed_f16: embed_f16.clone(),
            layers,
            final_norm: final_norm.clone(),
            lm_head: SpinOp::Q4Repack(head_q4_repack.clone()),
            tokenizer: tok,
            rope_cos: rope_cos.clone(),
            rope_sin: rope_sin.clone(),
            total_weight_bytes: tot_bytes,
            group_size: gs,
            residual_rot: res_rot.clone(),
        };

        let ppl = model.eval_heldout_ppl(4, &pool4)?;
        let gen_n = if fast_7b { 16 } else { 32 };
        let (_, _, dec_1t) = model.bench_batched_prefill_and_decode(&prompt_ids, gen_n.min(16), 4, &pool1);
        let (ttft_4t, pp_4t, dec_4t) = model.bench_batched_prefill_and_decode(&prompt_ids, gen_n, 4, &pool4);

        let tot_mib = tot_bytes as f64 / 1048576.0;
        let tot_bpw = (tot_bytes * 8) as f64 / total_params;
        let l_bpw = (layer_bytes * 8) as f64 / layer_params as f64;

        println!(
            "{:<28} {:>6.1}M {:>6.2} {:>6.2} {:>6.1} {:>6.1} {:>7.1} {:>7.3} {:>7.1}s",
            label, tot_mib, tot_bpw, l_bpw, dec_1t, dec_4t, pp_4t, ppl, total_comp_s
        );
        results.push(serde_json::json!({
            "model": model_repo, "label": label,
            "total_bytes": tot_bytes, "total_mib": tot_mib, "total_bpw": tot_bpw,
            "layer_bytes": layer_bytes, "layer_bpw": l_bpw,
            "decode_1t_tps": dec_1t, "decode_4t_tps": dec_4t,
            "prefill64_4t_tps": pp_4t, "ttft_4t_ms": ttft_4t,
            "heldout_ppl": ppl, "quant_s": q_s, "total_compile_s": total_comp_s,
        }));
        drop(model);
    }

    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn run_track_spec_prog(model_repo: String, out: PathBuf) -> Result<()> {
    println!("=== Phase 3 Tracks G1, G2, G6 & J: Progressive Precision Bitplanes + Exact Self-Speculative Decoding ({model_repo}) ===");
    let (arch, _, st, tok_bytes, has_bias) = load_hf_arch(&model_repo)?;
    let tok_calib = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let nl = arch.num_hidden_layers;

    // 1. Track G6: Post-QuaRot Information-Theoretic Entropy Analysis vs Original & Matched Random Control (single layer!)
    let orig_m = st.load_matrix_2d("model.layers.15.mlp.gate_proj.weight")?;
    let fast_r = FastResidualRotation::new(arch.hidden_size, 0x90A7_0536);
    let l15_rot = TransformedLayer::load_and_quarot_single(&st, 15, has_bias, Some(&fast_r), true, 0x90A7_0536 ^ 0x4444_ABCD)?;
    let entropy_bits = |q_vals: &[i8]| -> (f64, f64) {
        let mut c1 = [0u64; 16];
        let mut c2 = vec![0u64; 256];
        for &v in q_vals { c1[(v + 8).clamp(0, 15) as usize] += 1; }
        for pair in q_vals.chunks_exact(2) {
            let a = (pair[0] + 8).clamp(0, 15) as usize;
            let b = (pair[1] + 8).clamp(0, 15) as usize;
            c2[a * 16 + b] += 1;
        }
        let n1 = q_vals.len() as f64;
        let h1: f64 = c1.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / n1; -p * p.log2() }).sum();
        let n2 = (q_vals.len() / 2) as f64;
        let h2: f64 = c2.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / n2; -p * p.log2() }).sum();
        (h1, h2 - h1)
    };
    let q_orig = quantize_q4_mse(&orig_m);
    let q_rot = quantize_q4_mse(&l15_rot.gate_proj);
    let q_rand = q_rot.matched_random_control(0x1234);
    let (h1_o, hc_o) = entropy_bits(&q_orig.q_i8);
    let (h1_r, hc_r) = entropy_bits(&q_rot.q_i8);
    let (h1_rnd, hc_rnd) = entropy_bits(&q_rand.q_i8);
    println!(
        "[Track G6 Entropy L15.gate_proj] Orig: H1={h1_o:.4} H(X2|X1)={hc_o:.4} | QuaRot: H1={h1_r:.4} H(X2|X1)={hc_r:.4} | RandomCtrl: H1={h1_rnd:.4} H(X2|X1)={hc_rnd:.4}"
    );
    drop(orig_m);
    drop(l15_rot);

    // 2. Build ONE SINGLE MSB-first Progressive 4-bit BalancedOdd (`B=64`) Tied-QuaRot + Block-GPTQ model via streaming!
    let emb_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let emb_q4 = quantize_q4_mse(&emb_m);
    let embed_f16: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let head_op = SpinOp::Q4Repack(Q4Repack4x32::from_q4(&emb_q4));
    let mut tot_bytes = head_op.bytes() + final_norm.len() * 4;
    drop(emb_m);
    drop(emb_q4);

    let mut layers = Vec::with_capacity(nl);
    let mut l15_down_ma = Vec::new();
    let (res_rot, _) = stream_calibrate_model(
        &st,
        &arch,
        &tok_calib,
        has_bias,
        Some(0x90A7_0536),
        true,
        40,
        0.05,
        |l, tl, attn_u, o_u, mlp_u, down_u, hds, down_ma| {
            if l == 15 { l15_down_ma = down_ma.to_vec(); }
            let mats = [&tl.q_proj, &tl.k_proj, &tl.v_proj, &tl.o_proj, &tl.gate_proj, &tl.up_proj, &tl.down_proj];
            let us: [&BlockHinv; 7] = [attn_u, attn_u, attn_u, o_u, mlp_u, mlp_u, down_u];
            let mut ops = Vec::with_capacity(7);
            for p in 0..7 {
                let gbp = GroupBitplaneMatrix::compile_block_gptq(
                    mats[p], 4, 64, BitplaneGrid::BalancedOdd, Some(us[p]), Some(&hds[p]), 0.0,
                );
                tot_bytes += gbp.total_bytes();
                ops.push(SpinOp::GroupBp(gbp));
            }
            let mut it = ops.into_iter();
            layers.push(SpinLayer {
                input_norm: tl.input_norm.clone(), post_norm: tl.post_norm.clone(),
                q_proj: it.next().unwrap(), k_proj: it.next().unwrap(), v_proj: it.next().unwrap(),
                o_proj: it.next().unwrap(), gate_proj: it.next().unwrap(), up_proj: it.next().unwrap(),
                down_proj: it.next().unwrap(),
                q_bias: tl.q_bias.clone(), k_bias: tl.k_bias.clone(), v_bias: tl.v_bias.clone(),
                down_online_hadamard: tl.down_online_hadamard,
                down_hadamard_signs: tl.down_hadamard_signs.clone(),
            });
            Ok(())
        },
    )?;

    let (rope_cos, rope_sin) = precompute_spin_rope(&arch, 2048);
    let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = SpinLlamaModel {
        arch: arch.clone(), embed_f16, layers, final_norm,
        lm_head: head_op, tokenizer: tok, rope_cos, rope_sin,
        total_weight_bytes: tot_bytes, group_size: 64, residual_rot: res_rot,
    };

    let pool4 = FastSpinPool::new(4);
    let prompt = "Explain how photosynthesis works in plants, describing light reactions and the Calvin cycle clearly:";
    let prompt_ids: Vec<u32> = model.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();

    // Evaluate progressive truncation quality & speed from the EXACT SAME stored model!
    println!("\n--- Track G2: Progressive Precision (Same Single Stored 4-bit MSB-First Model!) ---");
    let mut prog_rows = Vec::new();
    let mut exact_4b_ids = Vec::new();
    for &ab in &[4usize, 3, 2] {
        let ppl = model.eval_heldout_ppl(ab, &pool4)?;
        let (ttft, pp, dec) = model.bench_batched_prefill_and_decode(&prompt_ids, 48, ab, &pool4);
        let active_mib: f64 = (model.layers.iter().map(|ly| {
            ly.q_proj.active_bytes(ab) + ly.k_proj.active_bytes(ab) + ly.v_proj.active_bytes(ab)
                + ly.o_proj.active_bytes(ab) + ly.gate_proj.active_bytes(ab) + ly.up_proj.active_bytes(ab) + ly.down_proj.active_bytes(ab)
        }).sum::<usize>() + model.lm_head.bytes()) as f64 / 1048576.0;
        println!(
            "  active_bits={ab}/4 | active_read={active_mib:>6.1}M | 4T_decode={dec:>6.1} t/s | PP={pp:>6.1} | TTFT={ttft:>5.1}ms | PPL={ppl:.3}"
        );
        if ab == 4 {
            let mut kv = KvCache::new(&arch);
            let mut ws = SpinWorkspace::new(&arch, prompt_ids.len() + 64, 64);
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                model.forward_token(tid, pos, &mut kv, &mut ws, 4, &pool4);
            }
            let mut nxt = model_runtime::spin_llm::argmax_f32(&ws.logits);
            exact_4b_ids.push(nxt);
            for step in 1..48 {
                model.forward_token(nxt, prompt_ids.len() - 1 + step, &mut kv, &mut ws, 4, &pool4);
                nxt = model_runtime::spin_llm::argmax_f32(&ws.logits);
                exact_4b_ids.push(nxt);
            }
        }
        prog_rows.push(serde_json::json!({
            "active_bits": ab, "active_mib": active_mib, "decode_4t_tps": dec,
            "prefill_4t_tps": pp, "ttft_ms": ttft, "heldout_ppl": ppl
        }));
    }

    println!("\n--- Track J: Shared-Weight Self-Speculative Decoding (100% Exact Greedy Equivalence to 4-bit!) ---");
    let mut spec_rows = Vec::new();
    for &(dbits, gamma) in &[(3usize, 2usize), (3, 3), (3, 4), (3, 5), (2, 2), (2, 3)] {
        let (gen_ids, acc, eff_tps, d_ms, v_ms) =
            model.generate_self_speculative_greedy(&prompt_ids, 48, dbits, 4, gamma, &pool4);
        let exact_match = gen_ids == exact_4b_ids;
        println!(
            "  draft={dbits}b -> verify=4b (gamma={gamma}): acc={:>5.1}% | eff={:>6.1} t/s | draft={:>5.1}ms verify={:>5.1}ms | exact_match={exact_match}",
            acc * 100.0, eff_tps, d_ms, v_ms
        );
        spec_rows.push(serde_json::json!({
            "draft_bits": dbits, "verify_bits": 4, "gamma": gamma,
            "acceptance_rate": acc, "effective_tps": eff_tps,
            "draft_ms": d_ms, "verify_ms": v_ms, "exact_match": exact_match
        }));
    }

    println!("\n--- Track G1: Activation-Conditioned Block Skipping Analysis (SwiGLU `down_proj` input sparsity) ---");
    let mut blk_rms: Vec<f32> = l15_down_ma.chunks(64).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
    blk_rms.sort_by(|a, b| a.total_cmp(b));
    let med_b = blk_rms[blk_rms.len() / 2];
    let p10_b = blk_rms[blk_rms.len() / 10];
    let max_b = *blk_rms.last().unwrap();
    println!(
        "  L15.down_proj 64-elem block RMS (post-QuaRot R4): p10={p10_b:.4} med={med_b:.4} max={max_b:.4} (ratio max/p10={:.2}x)",
        max_b / p10_b.max(1e-9)
    );

    let report = serde_json::json!({
        "model": model_repo,
        "g6_entropy": {
            "orig_h1": h1_o, "orig_cond_h": hc_o,
            "quarot_h1": h1_r, "quarot_cond_h": hc_r,
            "random_ctrl_h1": h1_rnd, "random_ctrl_cond_h": hc_rnd,
        },
        "g2_progressive": prog_rows,
        "j_self_speculative": spec_rows,
        "g1_block_sparsity_ratio_max_over_p10": max_b / p10_b.max(1e-9),
    });
    if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
    std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn run_track_moe(out: PathBuf) -> Result<()> {
    println!("=== Phase 3 Track H: First-Class MoE Compilation (Granite-3.1-1B-MoE 32E + DeepSeek-V2-Lite 64E) ===");
    let pool4 = FastSpinPool::new(4);
    let pool1 = FastSpinPool::new(1);
    let mut rows = Vec::new();

    // 1. Granite-3.1-1B-A400M-Instruct: 32 experts [1024, 1024], sweep active top_k = 1, 2, 4, 6, 8!
    let st_g = SafetensorsModel::open_hf("ibm-granite/granite-3.1-1b-a400m-instruct")?;
    let experts_g: Vec<MatrixF32> = (0..8)
        .map(|i| st_g.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", i))
        .collect::<Result<_>>()?;

    let q4_g: Vec<Q4Repack4x32> = experts_g.iter().map(|m| Q4Repack4x32::from_q4(&quantize_q4_mse(m))).collect();
    let bp4_g: Vec<GroupBitplaneMatrix> = experts_g.iter().map(|m| GroupBitplaneMatrix::compile(m, 4, 64, BitplaneGrid::TwosComplement, None, None, 0.0)).collect();
    let bp3_g: Vec<GroupBitplaneMatrix> = experts_g.iter().map(|m| GroupBitplaneMatrix::compile(m, 3, 64, BitplaneGrid::BalancedOdd, None, None, 0.0)).collect();

    let x_g: Vec<f32> = (0..1024).map(|i| ((i as f32 * 0.17).sin()) * 0.5).collect();
    let mut y_g = vec![0.0f32; 1024];
    let mut q8_a = PreparedAct::new(1024);
    let mut gbp_a = GroupPreparedAct::new(1024, 64);

    println!("\n--- Granite-3.1-1B-MoE ([1024x1024] experts): Active top_k = 1, 2, 4, 6, 8 (4T FastSpinPool) ---");
    for &k in &[1usize, 2, 4, 6, 8] {
        let iters = 120;
        let t0 = Instant::now();
        for _ in 0..iters {
            q8_a.prepare_q8(&x_g);
            for e in 0..k { q4_g[e].matvec_pool(&q8_a, &mut y_g, &pool4); }
        }
        let us_q4r = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            gbp_a.prepare(&x_g, 64);
            gbp_a.ensure_i16_lut();
            for e in 0..k { exec_group_bp_pool(&bp4_g[e], &x_g, &gbp_a, &mut y_g, 4, &pool4); }
        }
        let us_bp4 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            gbp_a.prepare(&x_g, 64);
            gbp_a.ensure_i16_lut();
            for e in 0..k { exec_group_bp_pool(&bp3_g[e], &x_g, &gbp_a, &mut y_g, 3, &pool4); }
        }
        let us_bp3 = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "  Granite top_k={k}: Q4Repack4x32={us_q4r:>6.1}us | BP4_g64_sharedLUT={us_bp4:>6.1}us ({:.2}x) | BP3_g64_sharedLUT={us_bp3:>6.1}us ({:.2}x)",
            us_q4r / us_bp4, us_q4r / us_bp3
        );
        rows.push(serde_json::json!({
            "model": "granite-3.1-1b-moe", "shape": [1024, 1024], "top_k": k, "threads": 4,
            "q4_repack_us": us_q4r, "bp4_g64_shared_us": us_bp4, "bp3_g64_shared_us": us_bp3,
            "bp4_vs_q4r": us_q4r / us_bp4, "bp3_vs_q4r": us_q4r / us_bp3
        }));
    }

    // 2. DeepSeek-V2-Lite-Chat (64 MoE experts, [1408, 2048] gate_proj, top_k = 6!)
    if let Ok(st_ds) = SafetensorsModel::open_hf("deepseek-ai/DeepSeek-V2-Lite-Chat") {
        let mut exps_ds = Vec::new();
        for i in 0..6 {
            if let Ok(m) = st_ds.load_matrix_2d(&format!("model.layers.1.mlp.experts.{i}.gate_proj.weight")) {
                exps_ds.push(m);
            }
        }
        if exps_ds.len() == 6 {
            let (r, c) = (exps_ds[0].rows, exps_ds[0].cols);
            println!("\n--- DeepSeek-V2-Lite-Chat (64E, [{r}x{c}] gate_proj, top_k = 6): 1T & 4T Shared-LUT ---");
            let q4_d: Vec<Q4Repack4x32> = exps_ds.iter().map(|m| Q4Repack4x32::from_q4(&quantize_q4_mse(m))).collect();
            let bp4_d: Vec<GroupBitplaneMatrix> = exps_ds.iter().map(|m| GroupBitplaneMatrix::compile(m, 4, 64, BitplaneGrid::TwosComplement, None, None, 0.0)).collect();
            let bp3_d: Vec<GroupBitplaneMatrix> = exps_ds.iter().map(|m| GroupBitplaneMatrix::compile(m, 3, 64, BitplaneGrid::BalancedOdd, None, None, 0.0)).collect();
            let x_d: Vec<f32> = (0..c).map(|i| ((i as f32 * 0.11).cos()) * 0.4).collect();
            let mut y_d = vec![0.0f32; r];
            let mut q8_d = PreparedAct::new(c);
            let mut gbp_d = GroupPreparedAct::new(c, 64);

            for (t, pool) in [(1usize, &pool1), (4usize, &pool4)] {
                let iters = 40;
                let t0 = Instant::now();
                for _ in 0..iters {
                    q8_d.prepare_q8(&x_d);
                    for e in 0..6 { q4_d[e].matvec_pool(&q8_d, &mut y_d, pool); }
                }
                let us_q4r = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let t1 = Instant::now();
                for _ in 0..iters {
                    gbp_d.prepare(&x_d, 64);
                    gbp_d.ensure_i16_lut();
                    for e in 0..6 { exec_group_bp_pool(&bp4_d[e], &x_d, &gbp_d, &mut y_d, 4, pool); }
                }
                let us_bp4 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let t2 = Instant::now();
                for _ in 0..iters {
                    gbp_d.prepare(&x_d, 64);
                    gbp_d.ensure_i16_lut();
                    for e in 0..6 { exec_group_bp_pool(&bp3_d[e], &x_d, &gbp_d, &mut y_d, 3, pool); }
                }
                let us_bp3 = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!(
                    "  DeepSeek-V2-Lite top_k=6 ({t}T): Q4Repack4x32={us_q4r:>6.0}us | BP4_g64={us_bp4:>6.0}us ({:.2}x) | BP3_g64={us_bp3:>6.0}us ({:.2}x)",
                    us_q4r / us_bp4, us_q4r / us_bp3
                );
                rows.push(serde_json::json!({
                    "model": "deepseek-v2-lite-chat", "shape": [r, c], "top_k": 6, "threads": t,
                    "q4_repack_us": us_q4r, "bp4_g64_shared_us": us_bp4, "bp3_g64_shared_us": us_bp3,
                    "bp4_vs_q4r": us_q4r / us_bp4, "bp3_vs_q4r": us_q4r / us_bp3
                }));
            }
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
        Cmd::Roofline { out } => {
            println!("=== Phase 3 Track C: Hardware Memory-Bandwidth Roofline & NVMe Ceiling ===");
            let rep = run_full_roofline(&PathBuf::from("artifacts/nvme_bw_scratch.bin"));
            println!("CPU: {}", rep.cpu_model);
            for p in &rep.measured_benchmarks {
                println!("  {:<20} {:>7.2}M {:>2}T {:<14} {:>8.2} GB/s", p.level, p.buffer_bytes as f64 / 1048576.0, p.threads, p.op, p.bw_gbs);
            }
            println!(
                "Summary: DRAM 1T={:.2} | 2T={:.2} | 4T={:.2} | 8T={:.2} GB/s | NVMe={:.2} GB/s",
                rep.peak_dram_read_1t_gbs, rep.peak_dram_read_2t_gbs, rep.peak_dram_read_4t_gbs,
                rep.peak_dram_read_8t_gbs, rep.nvme_seq_read_gbs
            );
            if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
            std::fs::write(&out, serde_json::to_string_pretty(&rep)?)?;
        }
        Cmd::ExportGguf { model, mode, out } => {
            let m = match mode.as_str() {
                "f16" => GgufExportMode::F16,
                "q4-mse" => GgufExportMode::ExactQ4Mse,
                other => anyhow::bail!("unknown mode '{other}'"),
            };
            let t0 = Instant::now();
            let bytes = export_hf_to_gguf(&model, &out, m)?;
            println!("Exported {} ({mode}) -> {} ({:.2} MiB) in {:.2}s", model, out.display(), bytes as f64 / 1048576.0, t0.elapsed().as_secs_f64());
        }
        Cmd::BenchSpin { model, mode, threads, gen_tokens, runs, skip_ppl, out } => {
            let t_load = Instant::now();
            let (arch, _, st, tok_bytes, has_bias) = load_hf_arch(&model)?;
            let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
            let m = build_spin_model_uncalibrated(&st, &arch, tok, has_bias, &mode)?;
            let load_s = t_load.elapsed().as_secs_f64();
            let pool_eval = FastSpinPool::new(4);
            let ppl = if skip_ppl { 0.0 } else { m.eval_heldout_ppl(4, &pool_eval)? };
            drop(pool_eval);
            let (hwm, rss) = process_rss_bytes();
            let prompt = "Explain how modern computer memory hierarchies (L1, L2, L3 cache and DRAM) affect the performance of matrix-vector multiplication during autoregressive language model decoding in clear technical prose, covering cache lines, prefetching, SIMD vector registers, and bandwidth rooflines:";
            let prompt_ids: Vec<u32> = m.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().take(64).copied().collect();

            println!(
                "SpinModel={} mode={} weight={:.2}MiB build={:.1}s PPL={:.3} PeakRSS={:.1}MiB (prompt={} toks)",
                model, mode, m.total_weight_bytes as f64 / 1048576.0, load_s, ppl, hwm as f64 / 1048576.0, prompt_ids.len()
            );
            let tlist: Vec<usize> = threads.split(',').filter_map(|s| s.trim().parse().ok()).collect();
            let mut rows = Vec::new();
            for &t in &tlist {
                let pool = FastSpinPool::new(t);
                let _ = m.bench_batched_prefill_and_decode(&prompt_ids, 4, 4, &pool);
                let mut decs = Vec::with_capacity(runs);
                let mut prefs = Vec::with_capacity(runs);
                let mut ttfts = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let (ttft, pref, dec) = m.bench_batched_prefill_and_decode(&prompt_ids, gen_tokens, 4, &pool);
                    ttfts.push(ttft);
                    prefs.push(pref);
                    decs.push(dec);
                }
                let (d_med, d_std, _) = stats(&mut decs);
                let (p_med, p_std, _) = stats(&mut prefs);
                let (t_med, _t_std, t_p95) = stats(&mut ttfts);
                let bw = (m.total_weight_bytes as f64 * d_med) / 1e9;
                println!(
                    "  T={t}: decode={d_med:>6.2}±{d_std:.2} t/s (BW={bw:.2} GB/s) | PP64={p_med:>6.1}±{p_std:.1} t/s | TTFT={t_med:.1}ms (p95={t_p95:.1}ms)"
                );
                rows.push(serde_json::json!({
                    "engine": "latent0_p3_spin", "model": model, "mode": mode, "threads": t,
                    "weight_bytes": m.total_weight_bytes, "weight_mib": m.total_weight_bytes as f64 / 1048576.0,
                    "decode_med_tps": d_med, "decode_std_tps": d_std, "eff_bw_gbs": bw,
                    "prefill64_med_tps": p_med, "prefill64_std_tps": p_std,
                    "ttft_med_ms": t_med, "ttft_p95_ms": t_p95,
                    "heldout_ppl": ppl, "peak_rss_mib": hwm as f64 / 1048576.0, "rss_mib": rss as f64 / 1048576.0,
                }));
            }
            if let Some(p) = out {
                if let Some(par) = p.parent() { std::fs::create_dir_all(par)?; }
                std::fs::write(&p, serde_json::to_string_pretty(&rows)?)?;
            }
        }
        Cmd::TrackSub3Bit { model, fast_7b, out } => run_track_sub3bit(model, fast_7b, out)?,
        Cmd::TrackSpecProg { model, out } => run_track_spec_prog(model, out)?,
        Cmd::TrackMoe { out } => run_track_moe(out)?,
        Cmd::TrackStreamV3 { model, mode, pkg_out, bundle_exe, zstd_level, max_layers, compile_only, out } => {
            let wm = match mode.as_str() {
                "q4_repack" => V3WeightMode::Q4Repack4x32,
                "q4_repack_fast" => V3WeightMode::Q4RepackFast,
                "bp3_g64" => V3WeightMode::GroupBp3B64,
                "bp3_g128" => V3WeightMode::GroupBp3B128,
                "bp4_g64" => V3WeightMode::GroupBp4B64,
                other => anyhow::bail!("unknown v3 mode '{other}'"),
            };
            let t0 = Instant::now();
            let (man, bytes) = compile_hf_to_latent_v3(&model, &pkg_out, wm, zstd_level, max_layers)?;
            println!(
                "Compiled .latent v3 ({model}, {mode}, zstd={zstd_level}) -> {} ({:.2} MiB, {}L, max_layer={:.2} MiB) in {:.1}s",
                pkg_out.display(), bytes as f64 / 1048576.0, man.layer_chunks.len(),
                man.max_layer_raw_bytes as f64 / 1048576.0, t0.elapsed().as_secs_f64()
            );
            let run_target = if let Some(ref exe_out) = bundle_exe {
                let rt = std::env::current_exe()?.parent().unwrap().join("latent-stream-run");
                let (cb, pb, tb) = bundle_v3_standalone_executable(&rt, &pkg_out, exe_out)?;
                println!(
                    "Bundled standalone streaming executable -> {} (code={:.2}M + pkg={:.2}M = {:.2}M)",
                    exe_out.display(), cb as f64 / 1048576.0, pb as f64 / 1048576.0, tb as f64 / 1048576.0
                );
                exe_out.clone()
            } else {
                pkg_out.clone()
            };
            if compile_only {
                return Ok(());
            }

            // Benchmark chunk-streaming strategies in clean subprocesses so VmHWM (peak RSS) is 100% isolated per mode!
            let prompt = "Explain how photosynthesis works in two clear sentences:";
            let mut results = Vec::new();
            let modes = if zstd_level > 0 {
                vec![StreamMode::ZstdRing, StreamMode::Hybrid { ram_budget_mib: 512 }]
            } else {
                vec![StreamMode::Resident, StreamMode::MmapEvict, StreamMode::PreadRing, StreamMode::Hybrid { ram_budget_mib: 512 }]
            };
            for sm in modes {
                let r = run_streaming_v3(&run_target, sm, prompt, 16, 4, true)?;
                println!(
                    "  [{:<16}] pinned={:>2}/{} | startup={:>6.1}ms | ttft={:>6.1}ms | dec={:>5.2} t/s | cur_rss={:>6.1}M | stream={:.2} GB/s | out='{}'",
                    r.mode, r.pinned_layers, r.total_layers, r.startup_ms, r.ttft_ms, r.decode_tps, r.current_rss_mib, r.effective_stream_gbs,
                    &r.generated_text.chars().take(60).collect::<String>()
                );
                results.push(r);
            }
            if let Some(p) = out.parent() { std::fs::create_dir_all(p)?; }
            std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
            println!("Wrote {}", out.display());
        }
    }
    Ok(())
}
