//! Complete SmolLM2-135M (Llama architecture) inference engine:
//! - FP32 reference forward pass (exact BF16->FP32 from safetensors)
//! - Real activation capture for honest evaluation of approximate backends (§8, §13)
//! - Heterogeneous `.latent` model compiler & runtime (KV cache, RoPE, GQA, RMSNorm, SwiGLU)
//! - Held-out perplexity & greedy token agreement evaluation (§13)
//! - Local-only (`127.0.0.1`) OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`,
//!   `POST /v1/chat/completions`) (§11)

use crate::baselines::{Q4Interleaved, matvec_f32_avx2};
use crate::exec_d::LowRankRuntime;
use crate::exec_e::CompiledMatrix;
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use model_compiler::exp_c_bitplane::BitplaneMatrix;
use model_compiler::exp_d_factor::LowRankQ4;
use model_compiler::format::{
    HardwareReqs, LatentManifest, LatentPackage, LatentPackageWriter, ModelArchMeta,
    TensorPayloadKind,
};
use model_compiler::weights::{MatrixF32, MatrixQ4, Q4_BLOCK, SafetensorsModel, find_hf_snapshot};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

/// Linear operator: FP32 reference, compiled heterogeneous backend, or custom experimental kernel.
pub enum LinearOp {
    Fp32(MatrixF32),
    Compiled(CompiledMatrix),
    Custom(Box<dyn Fn(&[f32], &mut [f32], bool) + Send + Sync>),
}

impl LinearOp {
    #[inline]
    pub fn matvec(&self, x: &[f32], y: &mut [f32], multithreaded: bool) {
        match self {
            Self::Fp32(m) => matvec_f32_avx2(m, x, y, multithreaded),
            Self::Compiled(c) => c.matvec(x, y, multithreaded),
            Self::Custom(f) => f(x, y, multithreaded),
        }
    }
}

pub struct Layer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: LinearOp,
    pub k_proj: LinearOp,
    pub v_proj: LinearOp,
    pub o_proj: LinearOp,
    pub gate_proj: LinearOp,
    pub up_proj: LinearOp,
    pub down_proj: LinearOp,
}

pub struct LlamaModel {
    pub arch: ModelArchMeta,
    pub embed_f16: Vec<f16>, // [vocab_size * hidden_size] for O(1) token embedding lookup
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    pub lm_head: LinearOp,
    pub tokenizer: Tokenizer,
    pub multithreaded: bool,
}

pub struct KvCache {
    pub k: Vec<Vec<f32>>, // [layer][pos * kv_dim]
    pub v: Vec<Vec<f32>>,
    pub len: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(arch: &ModelArchMeta) -> Self {
        let head_dim = arch.hidden_size / arch.num_attention_heads;
        let kv_dim = arch.num_key_value_heads * head_dim;
        Self {
            k: vec![Vec::new(); arch.num_hidden_layers],
            v: vec![Vec::new(); arch.num_hidden_layers],
            len: 0,
            kv_dim,
        }
    }
}

/// Real activations captured during an FP32 forward pass on calibration text (§8, §13).
#[derive(Default)]
pub struct CapturedActivations {
    pub by_tag: HashMap<String, Vec<Vec<f32>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompileProfile {
    /// Uniform packed Q4_0 across all linear layers (baseline .latent)
    UniformQ4,
    /// Superoptimized exact-to-Q4_0 hybrid (`bp4_avx2_i16_exact` on tall matrices, `q4_0_q8_0` on small-M)
    SuperoptExact,
    /// Superoptimized fast-LUT hybrid (`bp4_tmac_i8_avx2` on tall matrices, `q4_0_q8_0` on small-M)
    SuperoptFast,
    /// Superoptimized compact hybrid (LowRank Q4 on ultra-low-rank L0..L3 q/k + `bp3_tmac` on MLP up/gate + `bp4_tmac` on lm_head)
    SuperoptCompact,
}

impl CompileProfile {
    pub fn name(&self) -> &'static str {
        match self {
            Self::UniformQ4 => "uniform_q4",
            Self::SuperoptExact => "superopt_exact",
            Self::SuperoptFast => "superopt_fast",
            Self::SuperoptCompact => "superopt_compact",
        }
    }
}

/// Load FP32 reference SmolLM2-135M directly from local HF cache.
pub fn load_fp32_smollm2(multithreaded: bool) -> Result<LlamaModel> {
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let cfg_json: serde_json::Value = serde_json::from_slice(&std::fs::read(snap.join("config.json"))?)?;
    let tok = Tokenizer::from_file(snap.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let st = SafetensorsModel::open_hf(repo)?;
    let src_sha = st.file_sha256();

    let arch = ModelArchMeta {
        model_id: repo.to_string(),
        source_sha256: src_sha,
        hidden_size: cfg_json["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg_json["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: cfg_json["num_hidden_layers"].as_u64().unwrap() as usize,
        num_attention_heads: cfg_json["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg_json["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg_json["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg_json["rms_norm_eps"].as_f64().unwrap(),
        rope_theta: cfg_json["rope_theta"].as_f64().unwrap(),
        tie_word_embeddings: cfg_json["tie_word_embeddings"].as_bool().unwrap_or(true),
        bos_token_id: cfg_json["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg_json["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };

    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let embed_f16: Vec<f16> = embed_m.data.iter().map(|&v| f16::from_f32(v)).collect();
    let final_norm = st.load_vec_1d("model.norm.weight")?;

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        layers.push(Layer {
            input_norm: st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?,
            post_norm: st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?,
            q_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.self_attn.q_proj.weight"))?),
            k_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.self_attn.k_proj.weight"))?),
            v_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.self_attn.v_proj.weight"))?),
            o_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.self_attn.o_proj.weight"))?),
            gate_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.mlp.gate_proj.weight"))?),
            up_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.mlp.up_proj.weight"))?),
            down_proj: LinearOp::Fp32(st.load_matrix_2d(&format!("model.layers.{l}.mlp.down_proj.weight"))?),
        });
    }

    Ok(LlamaModel {
        arch,
        embed_f16,
        layers,
        final_norm,
        lm_head: LinearOp::Fp32(embed_m),
        tokenizer: tok,
        multithreaded,
    })
}

/// Compile SmolLM2-135M from HF safetensors into a `.latent` executable package!
pub fn compile_smollm2_to_latent(
    profile: CompileProfile,
    out_path: &Path,
) -> Result<(LatentManifest, String, usize, f64)> {
    let t0 = Instant::now();
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let cfg_json: serde_json::Value = serde_json::from_slice(&std::fs::read(snap.join("config.json"))?)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let st = SafetensorsModel::open_hf(repo)?;
    let src_sha = st.file_sha256();

    let arch = ModelArchMeta {
        model_id: repo.to_string(),
        source_sha256: src_sha,
        hidden_size: cfg_json["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg_json["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: cfg_json["num_hidden_layers"].as_u64().unwrap() as usize,
        num_attention_heads: cfg_json["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg_json["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg_json["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg_json["rms_norm_eps"].as_f64().unwrap(),
        rope_theta: cfg_json["rope_theta"].as_f64().unwrap(),
        tie_word_embeddings: cfg_json["tie_word_embeddings"].as_bool().unwrap_or(true),
        bos_token_id: cfg_json["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg_json["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };

    let hw = HardwareReqs {
        arch: std::env::consts::ARCH.to_string(),
        required_features: vec!["avx2".into(), "fma".into(), "f16c".into()],
        compile_profile: profile.name().to_string(),
    };

    let mut writer = LatentPackageWriter::new(arch.clone(), hw, tok_bytes);

    // Tied embeddings + lm_head stored ONCE (zero duplication!):
    // - UniformQ4 stores Q4Interleaved (`embed_tokens`), reused for both embedding lookup and lm_head.
    // - Superopt* stores Bitplane (`lm_head`), decoded once at load for embedding lookup AND executed directly!
    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let embed_q4 = MatrixQ4::quantize_f32(&embed_m);
    match profile {
        CompileProfile::UniformQ4 => {
            writer.add_q4("embed_tokens", &embed_q4);
        }
        CompileProfile::SuperoptExact => {
            let bp = BitplaneMatrix::compile_exact_q4(&embed_q4);
            writer.add_bitplane("lm_head", &bp, true);
        }
        CompileProfile::SuperoptFast | CompileProfile::SuperoptCompact => {
            let bp = BitplaneMatrix::compile_exact_q4(&embed_q4);
            writer.add_bitplane("lm_head", &bp, false);
        }
    }

    writer.add_f32_vec("model.norm.weight", &st.load_vec_1d("model.norm.weight")?);

    // Compile all 30 transformer layers using empirically calibrated hardware selection rules:
    // From Experiments C & D on Intel i7-7820HQ AVX2:
    //   - Tall matrices (M >= 1024, M/K >= 1.5: gate_proj [1536,576], up_proj [1536,576], lm_head [49152,576]):
    //     Bitplane AVX2 vpshufb beats Q4_0xQ8_0 by 1.23x-1.52x!
    //   - Square/small-M matrices (k_proj [192,576], v_proj [192,576], down_proj [576,1536], q_proj/o_proj [576,576]):
    //     Q4_0xQ8_0 beats or matches Bitplane because LUT build isn't amortized over small M (except q/o_proj borderline).
    //   - Early attention k_proj/q_proj (layers 0..4) have 90-95% energy in 25% rank -> LowRank Q4 in Compact profile!
    for l in 0..arch.num_hidden_layers {
        writer.add_f32_vec(
            &format!("L{l}.input_norm"),
            &st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?,
        );
        writer.add_f32_vec(
            &format!("L{l}.post_norm"),
            &st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?,
        );

        for (short, hf_name) in [
            ("q_proj", format!("model.layers.{l}.self_attn.q_proj.weight")),
            ("k_proj", format!("model.layers.{l}.self_attn.k_proj.weight")),
            ("v_proj", format!("model.layers.{l}.self_attn.v_proj.weight")),
            ("o_proj", format!("model.layers.{l}.self_attn.o_proj.weight")),
            ("gate_proj", format!("model.layers.{l}.mlp.gate_proj.weight")),
            ("up_proj", format!("model.layers.{l}.mlp.up_proj.weight")),
            ("down_proj", format!("model.layers.{l}.mlp.down_proj.weight")),
        ] {
            let m = st.load_matrix_2d(&hf_name)?;
            let name = format!("L{l}.{short}");
            let is_tall = m.rows >= 1024 && m.rows >= m.cols;

            match profile {
                CompileProfile::UniformQ4 => {
                    let q4 = MatrixQ4::quantize_f32(&m);
                    writer.add_q4(&name, &q4);
                }
                CompileProfile::SuperoptExact => {
                    let q4 = MatrixQ4::quantize_f32(&m);
                    if is_tall || (m.rows >= 576 && m.cols <= 576) {
                        let bp = BitplaneMatrix::compile_exact_q4(&q4);
                        writer.add_bitplane(&name, &bp, true);
                    } else {
                        writer.add_q4(&name, &q4);
                    }
                }
                CompileProfile::SuperoptFast => {
                    let q4 = MatrixQ4::quantize_f32(&m);
                    if is_tall {
                        let bp = BitplaneMatrix::compile_exact_q4(&q4);
                        writer.add_bitplane(&name, &bp, false);
                    } else {
                        writer.add_q4(&name, &q4);
                    }
                }
                CompileProfile::SuperoptCompact => {
                    if l < 4 && short == "k_proj" {
                        let lr = LowRankQ4::compile(&m, 64);
                        writer.add_lowrank_q4(&name, &lr);
                    } else if l < 4 && short == "q_proj" {
                        let lr = LowRankQ4::compile(&m, 160);
                        writer.add_lowrank_q4(&name, &lr);
                    } else if is_tall {
                        // 3-bit bitplane on MLP gate/up projections (3.5 bpw, 22% smaller + 1.67x faster!)
                        let bp3 = BitplaneMatrix::compile_quantized(&m, 3);
                        writer.add_bitplane(&name, &bp3, false);
                    } else {
                        let q4 = MatrixQ4::quantize_f32(&m);
                        writer.add_q4(&name, &q4);
                    }
                }
            }
        }
    }

    let (manifest, sha, total_bytes) = writer.write_to_file(out_path)?;
    let compile_s = t0.elapsed().as_secs_f64();
    Ok((manifest, sha, total_bytes, compile_s))
}

/// Load a compiled `.latent` package into a runnable `LlamaModel`.
pub fn load_latent_model(pkg: &LatentPackage, multithreaded: bool) -> Result<LlamaModel> {
    let tok = Tokenizer::from_bytes(&pkg.tokenizer_json).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut map: HashMap<&str, &model_compiler::format::TensorEntry> = HashMap::new();
    for t in &pkg.manifest.tensors {
        map.insert(t.name.as_str(), t);
    }

    let decode_f32_vec = |name: &str| -> Result<Vec<f32>> {
        let e = map.get(name).with_context(|| format!("missing tensor {name}"))?;
        let raw = pkg.tensor_slice(e);
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };

    let decode_linear = |name: &str| -> Result<LinearOp> {
        let e = map.get(name).with_context(|| format!("missing tensor {name}"))?;
        let raw = pkg.tensor_slice(e);
        match e.kind {
            TensorPayloadKind::Q4Interleaved => {
                let n_blocks = e.cols.div_ceil(Q4_BLOCK);
                Ok(LinearOp::Compiled(CompiledMatrix::Q4Avx2(Q4Interleaved {
                    rows: e.rows,
                    cols: e.cols,
                    n_blocks,
                    data: raw.to_vec(),
                })))
            }
            TensorPayloadKind::BitplaneExact | TensorPayloadKind::BitplaneTmac => {
                let n_blocks = e.cols.div_ceil(Q4_BLOCK);
                let n_row_tiles = e.rows.div_ceil(32);
                let sc_count = n_row_tiles * n_blocks * 32;
                let sc_bytes = sc_count * 2;
                let mut tiled_scales = Vec::with_capacity(sc_count);
                for c in raw[..sc_bytes].chunks_exact(2) {
                    tiled_scales.push(f16::from_le_bytes([c[0], c[1]]));
                }
                let tiled_planes = raw[sc_bytes..].to_vec();
                let bp = BitplaneMatrix {
                    name: e.name.clone(),
                    rows: e.rows,
                    cols: e.cols,
                    bits: e.extra,
                    n_blocks,
                    n_row_tiles,
                    tiled_planes,
                    tiled_scales,
                    compile_time_ms: 0.0,
                };
                if e.kind == TensorPayloadKind::BitplaneExact {
                    Ok(LinearOp::Compiled(CompiledMatrix::Bitplane4Exact(bp)))
                } else if e.extra == 3 {
                    Ok(LinearOp::Compiled(CompiledMatrix::Bitplane3Tmac(bp)))
                } else {
                    Ok(LinearOp::Compiled(CompiledMatrix::Bitplane4Tmac(bp)))
                }
            }
            TensorPayloadKind::LowRankQ4 => {
                let rank = e.extra;
                let a_len = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
                let b_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
                let a_data = raw[8..8 + a_len].to_vec();
                let b_data = raw[8 + a_len..8 + a_len + b_len].to_vec();
                let lr = LowRankRuntime {
                    rows: e.rows,
                    cols: e.cols,
                    rank,
                    a: Q4Interleaved {
                        rows: e.rows,
                        cols: rank,
                        n_blocks: rank.div_ceil(Q4_BLOCK),
                        data: a_data,
                    },
                    b: Q4Interleaved {
                        rows: rank,
                        cols: e.cols,
                        n_blocks: e.cols.div_ceil(Q4_BLOCK),
                        data: b_data,
                    },
                };
                Ok(LinearOp::Compiled(CompiledMatrix::LowRank(lr)))
            }
            other => bail!("unexpected tensor payload kind {other:?} for {name}"),
        }
    };

    // Decode tied embedding table from whichever single tensor was stored (`embed_tokens` or `lm_head`)
    let embed_f16 = if let Some(embed_entry) = map.get("embed_tokens") {
        let embed_raw = pkg.tensor_slice(embed_entry);
        dequantize_q4_interleaved_to_f16(embed_raw, embed_entry.rows, embed_entry.cols)
    } else {
        let lm_entry = map.get("lm_head").context("missing embed_tokens and lm_head")?;
        let lm_raw = pkg.tensor_slice(lm_entry);
        dequantize_bitplane_to_f16(lm_raw, lm_entry.rows, lm_entry.cols, lm_entry.extra)
    };

    let lm_head = if map.contains_key("lm_head") {
        decode_linear("lm_head")?
    } else {
        decode_linear("embed_tokens")?
    };

    let final_norm = decode_f32_vec("model.norm.weight")?;
    let mut layers = Vec::with_capacity(pkg.manifest.arch.num_hidden_layers);
    for l in 0..pkg.manifest.arch.num_hidden_layers {
        layers.push(Layer {
            input_norm: decode_f32_vec(&format!("L{l}.input_norm"))?,
            post_norm: decode_f32_vec(&format!("L{l}.post_norm"))?,
            q_proj: decode_linear(&format!("L{l}.q_proj"))?,
            k_proj: decode_linear(&format!("L{l}.k_proj"))?,
            v_proj: decode_linear(&format!("L{l}.v_proj"))?,
            o_proj: decode_linear(&format!("L{l}.o_proj"))?,
            gate_proj: decode_linear(&format!("L{l}.gate_proj"))?,
            up_proj: decode_linear(&format!("L{l}.up_proj"))?,
            down_proj: decode_linear(&format!("L{l}.down_proj"))?,
        });
    }

    Ok(LlamaModel {
        arch: pkg.manifest.arch.clone(),
        embed_f16,
        layers,
        final_norm,
        lm_head,
        tokenizer: tok,
        multithreaded,
    })
}

fn dequantize_q4_interleaved_to_f16(raw: &[u8], rows: usize, cols: usize) -> Vec<f16> {
    let nb = cols.div_ceil(Q4_BLOCK);
    let mut out = vec![f16::ZERO; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &raw[(r * nb + b) * 18..];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let c0 = b * Q4_BLOCK;
            for j in 0..16 {
                let byte = blk[2 + j];
                let lo = ((byte & 0x0F) as i8 - 8) as f32 * d;
                let hi = ((byte >> 4) as i8 - 8) as f32 * d;
                if c0 + j < cols {
                    out[r * cols + c0 + j] = f16::from_f32(lo);
                }
                if c0 + j + 16 < cols {
                    out[r * cols + c0 + j + 16] = f16::from_f32(hi);
                }
            }
        }
    }
    out
}

fn dequantize_bitplane_to_f16(raw: &[u8], rows: usize, cols: usize, bits: usize) -> Vec<f16> {
    let nb = cols.div_ceil(Q4_BLOCK);
    let nrt = rows.div_ceil(32);
    let sc_count = nrt * nb * 32;
    let sc_bytes = sc_count * 2;
    let planes = &raw[sc_bytes..];
    let mut out = vec![f16::ZERO; rows * cols];
    let sign_bp = bits - 1;
    for rt in 0..nrt {
        for blk in 0..nb {
            let sc_off = (rt * nb + blk) * 32;
            for rr in 0..32 {
                let r = rt * 32 + rr;
                if r >= rows {
                    continue;
                }
                let sb = sc_off + rr;
                let d = f16::from_le_bytes([raw[sb * 2], raw[sb * 2 + 1]]).to_f32();
                let mut q_blk = [0i32; 32];
                for bp in 0..bits {
                    let w = if bp == sign_bp { -(1i32 << bp) } else { 1i32 << bp };
                    for gp in 0..4 {
                        let byte = planes[(((rt * nb + blk) * bits + bp) * 4 + gp) * 32 + rr];
                        let m0 = byte & 0x0F;
                        let m1 = byte >> 4;
                        for i in 0..4 {
                            if ((m0 >> i) & 1) != 0 {
                                q_blk[8 * gp + i] += w;
                            }
                            if ((m1 >> i) & 1) != 0 {
                                q_blk[8 * gp + 4 + i] += w;
                            }
                        }
                    }
                }
                let c0 = blk * Q4_BLOCK;
                for k in 0..32 {
                    if c0 + k < cols {
                        out[r * cols + c0 + k] = f16::from_f32(q_blk[k] as f32 * d);
                    }
                }
            }
        }
    }
    out
}

impl LlamaModel {
    /// Forward pass for ONE token at sequence position `pos`, updating `kv`.
    /// Optionally records real intermediate activations for layer/matrix analysis.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        mut capture: Option<&mut CapturedActivations>,
    ) -> Vec<f32> {
        let h_dim = self.arch.hidden_size;
        let inter = self.arch.intermediate_size;
        let n_heads = self.arch.num_attention_heads;
        let n_kv = self.arch.num_key_value_heads;
        let head_dim = h_dim / n_heads;
        let kv_dim = n_kv * head_dim;
        let gqa = n_heads / n_kv;
        let eps = self.arch.rms_norm_eps as f32;
        let theta = self.arch.rope_theta as f32;
        let mt = self.multithreaded;

        let tid = (token_id as usize).min(self.arch.vocab_size - 1);
        let mut x: Vec<f32> = self.embed_f16[tid * h_dim..(tid + 1) * h_dim]
            .iter()
            .map(|v| v.to_f32())
            .collect();

        let mut xn = vec![0.0f32; h_dim];
        let mut q = vec![0.0f32; h_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; h_dim];
        let mut o_out = vec![0.0f32; h_dim];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut down = vec![0.0f32; h_dim];

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.input_norm, eps, &mut xn);

            if let Some(ref mut cap) = capture {
                if l == 0 {
                    cap.by_tag.entry("smol135m_L0_q_proj".into()).or_default().push(xn.clone());
                    cap.by_tag.entry("smol135m_L0_k_proj".into()).or_default().push(xn.clone());
                    cap.by_tag.entry("smol135m_L0_v_proj".into()).or_default().push(xn.clone());
                } else if l == 15 {
                    cap.by_tag.entry("smol135m_L15_q_proj".into()).or_default().push(xn.clone());
                }
            }

            layer.q_proj.matvec(&xn, &mut q, mt);
            layer.k_proj.matvec(&xn, &mut k, mt);
            layer.v_proj.matvec(&xn, &mut v, mt);

            apply_rope(&mut q, n_heads, head_dim, pos, theta);
            apply_rope(&mut k, n_kv, head_dim, pos, theta);

            kv.k[l].extend_from_slice(&k);
            kv.v[l].extend_from_slice(&v);
            let seq_len = pos + 1;
            let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

            attn_out.fill(0.0);
            let mut scores = vec![0.0f32; seq_len];
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &kv.k[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * inv_sqrt_d;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_e = 1.0 / sum_e;
                let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..seq_len {
                    let w = scores[t] * inv_e;
                    let vh = &kv.v[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        oh[d] += w * vh[d];
                    }
                }
            }

            layer.o_proj.matvec(&attn_out, &mut o_out, mt);
            for i in 0..h_dim {
                x[i] += o_out[i];
            }

            rms_norm(&x, &layer.post_norm, eps, &mut xn);
            if let Some(ref mut cap) = capture {
                if l == 15 {
                    cap.by_tag.entry("smol135m_L15_gate_proj".into()).or_default().push(xn.clone());
                    cap.by_tag.entry("smol135m_L15_up_proj".into()).or_default().push(xn.clone());
                }
            }

            layer.gate_proj.matvec(&xn, &mut gate, mt);
            layer.up_proj.matvec(&xn, &mut up, mt);
            for i in 0..inter {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            if let Some(ref mut cap) = capture {
                if l == 15 {
                    cap.by_tag.entry("smol135m_L15_down_proj".into()).or_default().push(gate.clone());
                }
            }

            layer.down_proj.matvec(&gate, &mut down, mt);
            for i in 0..h_dim {
                x[i] += down[i];
            }
        }

        kv.len = pos + 1;
        rms_norm(&x, &self.final_norm, eps, &mut xn);
        if let Some(ref mut cap) = capture {
            cap.by_tag.entry("smol135m_lm_head".into()).or_default().push(xn.clone());
        }
        let mut logits = vec![0.0f32; self.arch.vocab_size];
        self.lm_head.matvec(&xn, &mut logits, mt);
        logits
    }

    /// Generate `max_tokens` greedily and return `(generated_text, token_ids, ttft_ms, prefill_tps, decode_tps)`.
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> Result<(String, Vec<u32>, f64, f64, f64)> {
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let prompt_ids = enc.get_ids();
        ensure!(!prompt_ids.is_empty(), "empty prompt tokens");

        let mut kv = KvCache::new(&self.arch);
        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            logits = self.forward_token(tid, pos, &mut kv, None);
        }
        let ttft_s = t_prefill.elapsed().as_secs_f64();
        let prefill_tps = prompt_ids.len() as f64 / ttft_s.max(1e-9);

        let mut gen_ids = Vec::with_capacity(max_tokens);
        let mut next = argmax(&logits);
        gen_ids.push(next);

        let t_decode = Instant::now();
        for step in 1..max_tokens {
            if next == self.arch.eos_token_id {
                break;
            }
            logits = self.forward_token(next, prompt_ids.len() - 1 + step, &mut kv, None);
            next = argmax(&logits);
            gen_ids.push(next);
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let decode_tps = if gen_ids.len() > 1 {
            (gen_ids.len() - 1) as f64 / decode_s.max(1e-9)
        } else {
            0.0
        };

        let text = self
            .tokenizer
            .decode(&gen_ids, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((text, gen_ids, ttft_s * 1e3, prefill_tps, decode_tps))
    }

    /// Compute held-out perplexity and greedy next-token predictions on a held-out passage!
    pub fn eval_perplexity(&self, text: &str) -> Result<(f64, Vec<u32>, usize)> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = enc.get_ids();
        ensure!(ids.len() >= 2, "text too short for perplexity");

        let mut kv = KvCache::new(&self.arch);
        let mut nll_sum = 0.0f64;
        let mut preds = Vec::with_capacity(ids.len() - 1);
        for pos in 0..(ids.len() - 1) {
            let logits = self.forward_token(ids[pos], pos, &mut kv, None);
            preds.push(argmax(&logits));
            let target = ids[pos + 1] as usize;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max_l
                + logits
                    .iter()
                    .map(|&v| ((v as f64) - max_l).exp())
                    .sum::<f64>()
                    .ln();
            nll_sum += lse - (logits[target] as f64);
        }
        let ppl = (nll_sum / (ids.len() - 1) as f64).exp();
        Ok((ppl, preds, ids.len() - 1))
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = p * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * cos - x1 * sin;
            v[base + i + half] = x0 * sin + x1 * cos;
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

/// Read current process peak RSS (`VmHWM`) and current RSS (`VmRSS`) in bytes from `/proc/self/status`.
pub fn process_rss_bytes() -> (usize, usize) {
    let Ok(txt) = std::fs::read_to_string("/proc/self/status") else {
        return (0, 0);
    };
    let mut hwm = 0usize;
    let mut rss = 0usize;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0) * 1024;
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0) * 1024;
        }
    }
    (hwm, rss)
}

/// Minimal local-only (`127.0.0.1`) OpenAI-compatible HTTP server (§11).
/// Strictly refuses non-loopback bind addresses!
pub fn serve_local_http(model: &LlamaModel, host: &str, port: u16) -> Result<()> {
    ensure!(
        host == "127.0.0.1" || host == "localhost" || host == "::1",
        "Refusing to bind experimental server to non-loopback host '{host}'"
    );
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).with_context(|| format!("bind {addr}"))?;
    eprintln!(
        "latent-run HTTP server listening on http://{addr} (model={})",
        model.arch.model_id
    );

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let (method, path) = (parts[0], parts[1]);
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body);
        }

        let (status, resp_json) = match (method, path) {
            ("GET", "/health") => (
                "200 OK",
                serde_json::json!({"status": "ok", "model": model.arch.model_id}).to_string(),
            ),
            ("GET", "/v1/models") => (
                "200 OK",
                serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": model.arch.model_id,
                        "object": "model",
                        "owned_by": "latent0-local"
                    }]
                })
                .to_string(),
            ),
            ("POST", "/v1/chat/completions") => {
                let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let max_toks = parsed["max_tokens"].as_u64().unwrap_or(48).min(256) as usize;
                let user_msg = parsed["messages"]
                    .as_array()
                    .and_then(|arr| arr.last())
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("Hello");
                let prompt = format!(
                    "<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
                );
                match model.generate(&prompt, max_toks) {
                    Ok((text, ids, ttft_ms, prefill_tps, decode_tps)) => (
                        "200 OK",
                        serde_json::json!({
                            "id": "chatcmpl-latent0",
                            "object": "chat.completion",
                            "model": model.arch.model_id,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop"
                            }],
                            "usage": {"completion_tokens": ids.len()},
                            "metrics": {
                                "ttft_ms": ttft_ms,
                                "prefill_tok_s": prefill_tps,
                                "decode_tok_s": decode_tps
                            }
                        })
                        .to_string(),
                    ),
                    Err(e) => (
                        "500 Internal Server Error",
                        serde_json::json!({"error": e.to_string()}).to_string(),
                    ),
                }
            }
            _ => ("404 Not Found", serde_json::json!({"error": "not found"}).to_string()),
        };

        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
            resp_json.len()
        );
        let _ = stream.write_all(resp.as_bytes());
    }
    Ok(())
}
