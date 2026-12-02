//! SmolLM2 (Llama architecture) loading and a minimal, explicit FP32 forward pass.
//!
//! The forward pass is written out by hand (instead of using `candle-transformers`)
//! because Latent0 needs to (a) feed *embeddings* rather than token ids into the
//! model, (b) read the final *residual stream* rather than logits, and (c) run
//! the very same code on original and transformed weights.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const DEFAULT_MODEL_ID: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub rope_interleaved: bool,
    #[serde(default)]
    pub hidden_act: String,
    /// "llama" (SmolLM2) or "qwen2" (Qwen2/2.5: q/k/v projections carry a bias)
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    /// explicit per-head size (Qwen3: 128 while hidden/heads = 64); default hidden/heads
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// GLM: RoPE on the first `head_dim × partial_rotary_factor` dims of each head only
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Mixture of experts (GraniteMoE): experts per layer and experts selected per token
    #[serde(default)]
    pub num_local_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// Granite scalar multipliers (folded into public weights at load, see `canonical_tensor`;
    /// the embedding multiplier is applied to input embeddings only, not to the tied head)
    #[serde(default)]
    pub embedding_multiplier: Option<f64>,
    #[serde(default)]
    pub attention_multiplier: Option<f64>,
    #[serde(default)]
    pub residual_multiplier: Option<f64>,
    #[serde(default)]
    pub logits_scaling: Option<f64>,
    /// MoE in the dense view (set by `load_config`): `intermediate_size` = experts × expert size
    #[serde(skip)]
    pub moe: Option<Moe>,
    /// Vision-language model (Idefics3 / SmolVLM): this Config is the text decoder's; the
    /// vision tower (client-side) is described here
    #[serde(skip)]
    pub vlm: Option<crate::vision::VisionCfg>,
    /// Multi-head latent attention (DeepSeek-V2/V3, GLM-5): set by `load_config`
    #[serde(skip)]
    pub mla: Option<Mla>,
    /// FP8 checkpoints: block size of the `weight_scale_inv` grids (dequantised on load)
    #[serde(skip)]
    pub fp8_block: Option<(usize, usize)>,
    /// GLM-5 DeepSeek sparse attention: the indexer keeps the top `index_topk` keys per query.
    /// This prototype runs full attention instead, which is exact only while the context is at
    /// most this many tokens; longer contexts are refused.
    #[serde(skip)]
    pub exact_context: Option<usize>,
    /// YaRN RoPE scaling (MLA models only)
    #[serde(skip)]
    pub yarn: Option<Yarn>,
}

/// Multi-head latent attention dimensions (per HF `GlmMoeDsaAttention` / DeepSeek MLA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mla {
    /// q low-rank width (None: a direct q_proj, DeepSeek-V2-Lite)
    pub q_lora: Option<usize>,
    pub kv_lora: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
}

/// Mixture-of-experts layout of the dense view ("option B": every expert is computed; the
/// client gates them, so workers never learn the routing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moe {
    /// routed experts (router rows)
    pub experts: usize,
    pub top_k: usize,
    /// rows of one expert's gate (and up) projection
    pub expert_inter: usize,
    /// shared experts (always on, gate 1), stored after the routed ones in the dense view
    pub shared: usize,
    /// the first `dense_layers` layers have a plain dense MLP (zero-padded to the common width)
    pub dense_layers: usize,
    /// GLM/DeepSeek routing: sigmoid scores, top-k chosen on score + correction bias, weights
    /// = chosen scores normalised and × `scale`. Otherwise: top-k softmax of the logits.
    pub sigmoid: bool,
    pub scale: f32,
    /// softmax routing only: false = DeepSeek-V2 "greedy" (softmax over all experts, the top-k
    /// probabilities kept as they are, × `scale`); true = top-k renormalised to sum 1
    pub norm_topk: bool,
    /// group-limited routing (DeepSeek): experts in `n_group` groups, only the best `topk_group`
    /// groups are eligible (1/1 = plain top-k)
    pub n_group: usize,
    pub topk_group: usize,
}

/// Experts eligible under group-limited routing. Group score: the max score (softmax, DeepSeek-V2
/// `group_limited_greedy`) or the sum of the top two biased scores (sigmoid, DeepSeek-V3 `noaux_tc`).
fn moe_eligible(moe: &Moe, choice: &[f64]) -> Vec<bool> {
    let n = choice.len();
    if moe.n_group <= 1 || moe.topk_group >= moe.n_group {
        return vec![true; n];
    }
    let per = n / moe.n_group;
    let gs: Vec<f64> = (0..moe.n_group)
        .map(|g| {
            let mut v: Vec<f64> = choice[g * per..(g + 1) * per].to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            if moe.sigmoid { v.iter().take(2).sum() } else { v[0] }
        })
        .collect();
    let mut gi: Vec<usize> = (0..moe.n_group).collect();
    gi.sort_by(|&a, &b| gs[b].total_cmp(&gs[a]).then(a.cmp(&b)));
    let mut ok = vec![false; n];
    for &g in gi.iter().take(moe.topk_group) {
        for e in &mut ok[g * per..(g + 1) * per] {
            *e = true;
        }
    }
    ok
}

/// YaRN RoPE scaling (DeepSeek-V2): blended inverse frequencies, a cos/sin factor and an
/// extra softmax scale (transformers `_compute_yarn_parameters`, `yarn_apply_mscale`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    pub attention_factor: Option<f64>,
}

fn yarn_mscale(scale: f64, m: f64) -> f64 {
    if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 }
}

impl Yarn {
    fn inv_freq(&self, dim: usize, base: f64) -> Vec<f64> {
        let corr = |rot: f64| (dim as f64 * (self.original_max / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
        // truncate = true (the transformers default)
        let low = corr(self.beta_fast).floor().max(0.0);
        let mut high = corr(self.beta_slow).ceil().min(dim as f64 - 1.0);
        if low == high {
            high += 0.001;
        }
        (0..dim / 2)
            .map(|i| {
                let pos = base.powf((2 * i) as f64 / dim as f64);
                let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                let extra = 1.0 - ramp;
                (1.0 / (self.factor * pos)) * (1.0 - extra) + (1.0 / pos) * extra
            })
            .collect()
    }
    /// multiplier of the cos/sin tables
    pub fn cos_factor(&self) -> f64 {
        self.attention_factor.unwrap_or_else(|| {
            if self.mscale != 0.0 && self.mscale_all_dim != 0.0 {
                yarn_mscale(self.factor, self.mscale) / yarn_mscale(self.factor, self.mscale_all_dim)
            } else {
                yarn_mscale(self.factor, 1.0)
            }
        })
    }
    /// multiplier of the attention softmax scale
    pub fn softmax_factor(&self) -> f64 {
        if self.mscale_all_dim != 0.0 { yarn_mscale(self.factor, self.mscale_all_dim).powi(2) } else { 1.0 }
    }
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    /// width of the query projection and of the attention output (heads × head_dim); equals
    /// hidden_size except for models with an explicit head_dim (Qwen3)
    pub fn q_dim(&self) -> usize {
        match self.mla {
            // MLA: the attention output (o_proj input) is heads × v_head_dim
            Some(m) => self.num_attention_heads * m.v,
            None => self.num_attention_heads * self.head_dim(),
        }
    }
    /// dims of each head that RoPE rotates (all, unless `partial_rotary_factor`)
    pub fn rotary_dim(&self) -> usize {
        match self.partial_rotary_factor {
            Some(f) if f > 0.0 && f < 1.0 => (((self.head_dim() as f64 * f) as usize) / 2 * 2).max(2),
            _ => self.head_dim(),
        }
    }
    /// Refuse contexts where this prototype's attention is no longer exact (GLM-5 DSA: full
    /// attention equals the sparse indexer's only up to `index_topk` keys).
    pub fn check_context(&self, total: usize) -> Result<()> {
        if let Some(n) = self.exact_context {
            ensure!(total <= n, "context of {total} tokens exceeds {n}: this model's sparse attention (DSA indexer) is not implemented; full attention is exact only up to {n} tokens");
        }
        Ok(())
    }
    /// RoPE inverse frequencies over the rotated dims (default, or YaRN-blended)
    pub fn rope_inv(&self) -> Vec<f64> {
        let rd = self.rotary_dim();
        match self.yarn {
            Some(y) => y.inv_freq(rd, self.rope_theta),
            None => (0..rd / 2).map(|i| 1.0 / self.rope_theta.powf((2 * i) as f64 / rd as f64)).collect(),
        }
    }
    /// multiplier of the RoPE cos/sin tables (YaRN attention factor; 1 otherwise)
    pub fn rope_cos_factor(&self) -> f64 {
        self.yarn.map_or(1.0, |y| y.cos_factor())
    }
    /// MLA attention softmax scale: (nope+rope)^-1/2, × YaRN mscale²
    pub fn mla_scale(&self) -> f64 {
        let m = self.mla.expect("MLA model");
        (1.0 / ((m.nope + m.rope) as f64).sqrt()) * self.yarn.map_or(1.0, |y| y.softmax_factor())
    }
    pub fn n_rep(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
    /// q/k/v projections have a bias (Qwen2 family). Applied on the trusted client after
    /// reconstruction (the bias is public), so the outsourced map stays purely linear.
    pub fn qkv_bias(&self) -> bool {
        self.attention_bias.unwrap_or(self.model_type == "qwen2")
    }
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.hidden_size > 16384
            || self.intermediate_size > 65536
            || self.num_hidden_layers > 256
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || (self.head_dim.is_none() && self.hidden_size % self.num_attention_heads != 0)
            || self.head_dim.is_some_and(|h| h == 0 || h > 1024)
            || self.num_attention_heads % self.num_key_value_heads != 0
            || self.head_dim() % 2 != 0
        {
            bail!("unsupported or unreasonable model config: {self:?}");
        }
        if self.rope_interleaved && self.mla.is_none() {
            bail!("interleaved RoPE is only supported with MLA (DeepSeek / GLM-5)");
        }
        if !self.hidden_act.is_empty() && self.hidden_act != "silu" {
            bail!("only SiLU MLPs are supported, got {}", self.hidden_act);
        }
        if !matches!(self.model_type.as_str(), "" | "llama" | "qwen2" | "qwen3" | "granitemoe" | "qwen3_moe" | "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2") {
            bail!("unsupported architecture {:?} (llama, qwen2, qwen3, granitemoe, qwen3_moe, glm4_moe, glm4_moe_lite, glm_moe_dsa and deepseek_v2 are supported)", self.model_type);
        }
        if matches!(self.model_type.as_str(), "granitemoe" | "qwen3_moe" | "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2") {
            let (e, k) = (self.num_local_experts.unwrap_or(0), self.num_experts_per_tok.unwrap_or(0));
            if e == 0 || k == 0 || k > e || e > 256 {
                bail!("bad MoE config: {e} experts, top-{k}");
            }
            // the attention multiplier is folded into q_proj's weight only
            if self.model_type == "granitemoe" && self.attention_bias == Some(true) {
                bail!("GraniteMoE with attention biases is not supported");
            }
        }
        if self.use_sliding_window {
            bail!("sliding-window attention is not supported");
        }
        if self.rope_scaling.as_ref().is_some_and(|v| !v.is_null()) {
            bail!("RoPE scaling is not supported by this prototype");
        }
        Ok(())
    }
}

/// Weights of one decoder layer. Shapes follow the HF convention `[out, in]`.
#[derive(Clone)]
pub struct LayerWeights {
    pub attn_norm: Tensor, // [hidden]
    pub q: Tensor,         // [heads*hd, hidden]
    pub k: Tensor,         // [kv*hd, hidden]
    pub v: Tensor,         // [kv*hd, hidden]
    pub o: Tensor,         // [hidden, heads*hd]
    pub mlp_norm: Tensor,  // [hidden]
    pub gate: Tensor,      // [inter, hidden]
    pub up: Tensor,        // [inter, hidden]
    pub down: Tensor,      // [hidden, inter]
    /// Qwen2: q/k/v biases `[heads*hd]`, `[kv*hd]`, `[kv*hd]`
    pub q_bias: Option<Tensor>,
    pub k_bias: Option<Tensor>,
    pub v_bias: Option<Tensor>,
    /// MoE router `[experts, hidden]` (public, small; evaluated on the client)
    pub router: Option<Tensor>,
    /// Qwen3: RMSNorm gains `[head_dim]` applied per head to q and k before RoPE (public,
    /// applied on the client after reconstruction)
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    /// GLM / DeepSeek router score-correction bias `[experts]` (choice only)
    pub router_bias: Option<Tensor>,
    /// MLA weights (q/k/v above are empty then)
    pub mla: Option<MlaWeights>,
}

/// One layer's multi-head latent attention weights (`[out, in]`).
#[derive(Clone)]
pub struct MlaWeights {
    /// q_a_proj and its norm gain (None without q LoRA: `q_b` is q_proj then)
    pub q_a: Option<Tensor>,
    pub q_a_norm: Option<Tensor>,
    pub q_b: Tensor,
    /// kv_a_proj_with_mqa `[kv_lora + rope, hidden]`, its norm gain `[kv_lora]`, kv_b `[heads·(nope+v), kv_lora]`
    pub kv_a: Tensor,
    pub kv_a_norm: Tensor,
    pub kv_b: Tensor,
    /// client-only loads of FP8 checkpoints keep q_b / kv_b in FP8 with their scale grids
    /// (GLM-5.3: ~4 GB instead of ~15 GB in f32); use [`Self::q_b_f32`] / [`Self::kv_b_f32`]
    pub q_b_scale: Option<Tensor>,
    pub kv_b_scale: Option<Tensor>,
    pub fp8_block: (usize, usize),
}

impl MlaWeights {
    fn f32_of(t: &Tensor, scale: &Option<Tensor>, block: (usize, usize)) -> Result<Tensor> {
        match scale {
            Some(sc) => dequant_fp8_grid(t, sc, block, "MLA expansion"),
            None => Ok(t.to_dtype(DType::F32)?),
        }
    }
    /// q_b (or q_proj) as f32, exactly as the full model holds it
    pub fn q_b_f32(&self) -> Result<Tensor> {
        Self::f32_of(&self.q_b, &self.q_b_scale, self.fp8_block)
    }
    pub fn kv_b_f32(&self) -> Result<Tensor> {
        Self::f32_of(&self.kv_b, &self.kv_b_scale, self.fp8_block)
    }
}

impl LayerWeights {
    pub fn named(&self) -> [(&'static str, &Tensor); 9] {
        [
            ("input_layernorm.weight", &self.attn_norm),
            ("self_attn.q_proj.weight", &self.q),
            ("self_attn.k_proj.weight", &self.k),
            ("self_attn.v_proj.weight", &self.v),
            ("self_attn.o_proj.weight", &self.o),
            ("post_attention_layernorm.weight", &self.mlp_norm),
            ("mlp.gate_proj.weight", &self.gate),
            ("mlp.up_proj.weight", &self.up),
            ("mlp.down_proj.weight", &self.down),
        ]
    }
}

/// The decoder stack only: everything between input embeddings and the final norm.
/// This is exactly (and only) what an untrusted processor receives.
#[derive(Clone)]
pub struct Transformer {
    pub cfg: Config,
    pub layers: Vec<LayerWeights>,
}

/// Public model components that the trusted requester side uses
/// (tokenizer, embedding table, final norm and tied LM head).
pub struct PublicModel {
    pub model_id: String,
    pub files: ModelFiles,
    pub transformer: Transformer,
    pub embed: Tensor,      // [vocab, hidden]  (also the tied LM head)
    pub final_norm: Tensor, // [hidden]
    /// untied LM head `[vocab, hidden]` when loaded (None: tied, or not loaded client-only)
    pub lm_head: Option<Tensor>,
    /// the LM head IS the embedding table (tied). Decided from the files, not from `lm_head`
    /// being None (a client-only load of an untied model also has `lm_head == None`).
    pub lm_head_is_embed: bool,
    pub tokenizer: tokenizers::Tokenizer,
    /// false for a client-only load: layer matrices are empty placeholders (the verified
    /// secret-sharing client needs only embeddings, biases, norms and the tokenizer)
    pub weights_loaded: bool,
    /// streamed plaintext reference (models larger than RAM): layers are loaded from this
    /// memory-mapped checkpoint one at a time on every pass, MoE layers routed experts only
    pub stream: Option<std::sync::Arc<candle_core::safetensors::MmapedSafetensors>>,
}

#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub config: PathBuf,
    /// first (or only) safetensors file; its directory is the HF snapshot revision
    pub weights: PathBuf,
    /// every safetensors shard (one entry for single-file models)
    pub weight_files: Vec<PathBuf>,
    pub tokenizer: PathBuf,
}

impl ModelFiles {
    pub fn total_size(&self) -> u64 {
        [&self.config, &self.tokenizer]
            .into_iter()
            .chain(&self.weight_files)
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum()
    }
}

/// Locate (downloading into the standard Hugging Face cache if needed) the model files.
/// Files are only ever opened read-only.
pub fn fetch_model_files(model_id: &str) -> Result<ModelFiles> {
    let api = hf_hub::api::sync::ApiBuilder::from_env()
        .build()
        .context("initialising Hugging Face hub client")?;
    let repo = api.model(model_id.to_string());
    let config = repo.get("config.json").context("fetching config.json")?;
    let tokenizer = repo.get("tokenizer.json").context("fetching tokenizer.json")?;
    let weight_files = match repo.get("model.safetensors") {
        Ok(p) => vec![p],
        Err(single) => {
            // sharded checkpoints: model.safetensors.index.json lists the shard files
            let index = repo
                .get("model.safetensors.index.json")
                .with_context(|| format!("fetching model.safetensors ({single}) or its index"))?;
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)?;
            let mut names: Vec<String> = v["weight_map"]
                .as_object()
                .context("index without weight_map")?
                .values()
                .filter_map(|x| x.as_str().map(str::to_owned))
                .collect();
            names.sort();
            names.dedup();
            let mut files = Vec::new();
            for n in names {
                if n.contains('/') || n.contains("..") || !n.ends_with(".safetensors") {
                    bail!("unexpected shard name {n:?}");
                }
                files.push(repo.get(&n).with_context(|| format!("fetching {n}"))?);
            }
            files
        }
    };
    Ok(ModelFiles { config, weights: weight_files[0].clone(), weight_files, tokenizer })
}

/// Memory-mapped view of all safetensors shards of a model (read-only).
pub fn mmap_weights(files: &ModelFiles) -> Result<candle_core::safetensors::MmapedSafetensors> {
    // SAFETY: the HF cache files are opened read-only and never modified (invariant).
    Ok(unsafe { candle_core::safetensors::MmapedSafetensors::multi(&files.weight_files)? })
}

/// Name of the LM head tensor (untied models have their own).
pub fn lm_head_name(cfg: &Config, st: &candle_core::safetensors::MmapedSafetensors) -> &'static str {
    if !cfg.tie_word_embeddings && st.get("lm_head.weight").is_ok() { "lm_head.weight" } else { "model.embed_tokens.weight" }
}

pub fn load_config(files: &ModelFiles) -> Result<Config> {
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&files.config)?)?;
    if raw["model_type"] == "idefics3" {
        // VLM: the decoder is a Llama text model; the vision tower runs on the client
        let mut cfg: Config = serde_json::from_value(raw["text_config"].clone()).context("idefics3 text_config")?;
        cfg.tie_word_embeddings = raw["tie_word_embeddings"].as_bool().unwrap_or(cfg.tie_word_embeddings);
        cfg.validate()?;
        cfg.vlm = Some(crate::vision::VisionCfg::from_idefics3(&raw)?);
        return Ok(cfg);
    }
    let mut raw = raw;
    let mla_glm = matches!(raw["model_type"].as_str(), Some("glm_moe_dsa" | "glm4_moe_lite" | "deepseek_v2"));
    let mut yarn = None;
    if mla_glm {
        // rope scaling: old-style `rope_scaling` or transformers-5 `rope_parameters`
        let rs = if raw["rope_scaling"].is_object() { raw["rope_scaling"].clone() } else { raw["rope_parameters"].clone() };
        let kind = rs["rope_type"].as_str().or(rs["type"].as_str()).unwrap_or("default").to_owned();
        match kind.as_str() {
            "default" => {}
            "yarn" => {
                let f = |k: &str| rs[k].as_f64();
                yarn = Some(Yarn {
                    factor: f("factor").context("yarn factor")?,
                    beta_fast: f("beta_fast").unwrap_or(32.0),
                    beta_slow: f("beta_slow").unwrap_or(1.0),
                    original_max: f("original_max_position_embeddings").context("yarn original_max_position_embeddings")?,
                    mscale: f("mscale").unwrap_or(0.0),
                    mscale_all_dim: f("mscale_all_dim").unwrap_or(0.0),
                    attention_factor: f("attention_factor"),
                });
                ensure!(rs["truncate"].as_bool().unwrap_or(true), "yarn with truncate=false is not supported");
            }
            k => bail!("MLA model with rope type {k:?} is not supported"),
        }
        if raw.get("rope_theta").is_none_or(|v| v.is_null()) && rs["rope_theta"].is_number() {
            raw["rope_theta"] = rs["rope_theta"].clone();
        }
        raw["rope_scaling"] = serde_json::Value::Null;
        // transformers 5 configs: rope in `rope_parameters`; `head_dim` there is the rope width
        raw["head_dim"] = raw["qk_rope_head_dim"].clone();
    }
    let mut cfg: Config = serde_json::from_value(raw.clone())?;
    if mla_glm {
        let u = |k: &str| -> Result<usize> { raw[k].as_u64().map(|v| v as usize).with_context(|| format!("MLA {k}")) };
        cfg.yarn = yarn;
        if raw["model_type"] == "glm_moe_dsa" {
            cfg.exact_context = Some(raw["index_topk"].as_u64().context("glm_moe_dsa index_topk")? as usize);
        }
        cfg.mla = Some(Mla { q_lora: raw["q_lora_rank"].as_u64().map(|v| v as usize), kv_lora: u("kv_lora_rank")?, nope: u("qk_nope_head_dim")?, rope: u("qk_rope_head_dim")?, v: u("v_head_dim")? });
        cfg.rope_interleaved = raw["rope_interleave"].as_bool().unwrap_or(true);
        ensure!(cfg.num_key_value_heads == cfg.num_attention_heads, "MLA expects one KV head per query head");
    }
    if raw["quantization_config"]["quant_method"] == "fp8" {
        let b = raw["quantization_config"]["weight_block_size"].as_array().context("fp8 weight_block_size")?;
        cfg.fp8_block = Some((b[0].as_u64().unwrap_or(128) as usize, b[1].as_u64().unwrap_or(128) as usize));
    }
    if cfg.model_type == "qwen3_moe" {
        // Qwen3-MoE: every layer sparse, softmax router with top-k renormalisation (= top-k
        // softmax, as GraniteMoE), experts of `moe_intermediate_size`
        ensure!(raw["decoder_sparse_step"].as_u64().unwrap_or(1) == 1, "qwen3_moe with dense layers between sparse ones (decoder_sparse_step > 1) is not supported");
        ensure!(raw["mlp_only_layers"].as_array().is_none_or(|a| a.is_empty()), "qwen3_moe with mlp_only_layers is not supported");
        ensure!(raw["norm_topk_prob"].as_bool().unwrap_or(false), "qwen3_moe without norm_topk_prob is not supported");
        cfg.num_local_experts = raw["num_experts"].as_u64().map(|v| v as usize);
        cfg.intermediate_size = raw["moe_intermediate_size"].as_u64().context("qwen3_moe moe_intermediate_size")? as usize;
    }
    let mut glm = None;
    if matches!(cfg.model_type.as_str(), "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2") {
        // GLM-4.5 / GLM-5: sigmoid (noaux_tc) routing, shared experts, the first layers dense
        let (n_group, topk_group) = (raw["n_group"].as_u64().unwrap_or(1).max(1) as usize, raw["topk_group"].as_u64().unwrap_or(1).max(1) as usize);
        ensure!(raw["n_routed_experts"].as_u64().unwrap_or(0) as usize % n_group == 0, "n_routed_experts not divisible by n_group");
        let deepseek = cfg.model_type == "deepseek_v2";
        if deepseek {
            // DeepSeek-V2: softmax scores, greedy top-k (group-limited with one group is the same)
            ensure!(raw["scoring_func"].as_str().unwrap_or("softmax") == "softmax", "deepseek_v2 with scoring_func {:?} is not supported", raw["scoring_func"]);
            ensure!(matches!(raw["topk_method"].as_str().unwrap_or("greedy"), "greedy" | "group_limited_greedy"), "deepseek_v2 topk_method {:?} is not supported", raw["topk_method"]);
        } else {
            ensure!(raw["norm_topk_prob"].as_bool().unwrap_or(true), "glm4_moe without norm_topk_prob is not supported");
        }
        let norm_topk = !deepseek || raw["norm_topk_prob"].as_bool().unwrap_or(false);
        cfg.num_local_experts = raw["n_routed_experts"].as_u64().map(|v| v as usize);
        let ei = raw["moe_intermediate_size"].as_u64().context("glm4_moe moe_intermediate_size")? as usize;
        let shared = raw["n_shared_experts"].as_u64().unwrap_or(0) as usize;
        let dense = raw["first_k_dense_replace"].as_u64().unwrap_or(0) as usize;
        let scale = raw["routed_scaling_factor"].as_f64().unwrap_or(1.0) as f32;
        glm = Some((ei, shared, dense, scale, cfg.intermediate_size, !deepseek, norm_topk, n_group, topk_group));
        cfg.intermediate_size = ei;
    }
    cfg.validate()?;
    if let Some((ei, shared, dense, scale, dense_inter, sigmoid, norm_topk, n_group, topk_group)) = glm {
        let (e, k) = (cfg.num_local_experts.unwrap(), cfg.num_experts_per_tok.unwrap());
        cfg.moe = Some(Moe { experts: e, top_k: k, expert_inter: ei, shared, dense_layers: dense, sigmoid, scale, norm_topk, n_group, topk_group });
        // one dense-view width for every layer: routed + shared experts, or the dense MLP
        cfg.intermediate_size = ((e + shared) * ei).max(if dense > 0 { dense_inter } else { 0 });
        return Ok(cfg);
    }
    if matches!(cfg.model_type.as_str(), "granitemoe" | "qwen3_moe") {
        // dense view: all experts' gate/up stacked, all down projections side by side
        let (e, k) = (cfg.num_local_experts.unwrap(), cfg.num_experts_per_tok.unwrap());
        cfg.moe = Some(Moe { experts: e, top_k: k, expert_inter: cfg.intermediate_size, shared: 0, dense_layers: 0, sigmoid: false, scale: 1.0, norm_topk: true, n_group: 1, topk_group: 1 });
        cfg.intermediate_size *= e;
    }
    Ok(cfg)
}

/// A tensor by its canonical (Llama) name, in the dense view every consumer uses (plaintext
/// model, registry quantisation, verifier). GraniteMoE is mapped here:
/// * `mlp.gate_proj` / `mlp.up_proj` = every expert's gate / up rows stacked `[E·I, d]`,
///   `mlp.down_proj` = every expert's down projection side by side `[d, E·I]`;
/// * `mlp.router.weight` = the router `[E, d]` (client-side only);
/// * `attention_multiplier` folded into `q_proj` (the protocol scales scores by 1/√hd),
///   `residual_multiplier` into `o_proj` and `down_proj`, `1/logits_scaling` into the final norm.
/// Other architectures are read as stored.
/// Rows `r0..r0+n` of a canonical (dense-view) matrix, f32 `[n, cols]`, without building the
/// whole matrix: for the MoE MLP of per-expert families, gate/up rows come from the experts that
/// own them (zero padding beyond), and down's rows are the experts' down rows side by side.
/// Equal to `canonical_tensor(name).narrow(0, r0, n)`. Registration of very large MoE layers
/// (GLM-5: one dense-view MLP is ~39 GB in f32) quantises row chunks from this.
pub fn canonical_rows(st: &candle_core::safetensors::MmapedSafetensors, cfg: &Config, name: &str, r0: usize, n: usize) -> Result<Tensor> {
    let dev = Device::Cpu;
    let mlp = name
        .strip_prefix("model.layers.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(i, tail)| Some((i.parse::<usize>().ok()?, tail.strip_prefix("mlp.")?.strip_suffix("_proj.weight")?)));
    let (Some(moe), Some((li, proj))) = (cfg.moe, mlp) else { return Ok(canonical_tensor(st, cfg, name)?.narrow(0, r0, n)?) };
    if !sparse_family(cfg) || !matches!(proj, "gate" | "up" | "down") {
        return Ok(canonical_tensor(st, cfg, name)?.narrow(0, r0, n)?);
    }
    let p = format!("model.layers.{li}.mlp.");
    let (w, ei, d) = (cfg.intermediate_size, moe.expert_inter, cfg.hidden_size);
    if li < moe.dense_layers {
        // a dense MLP zero-padded to the common width W
        let have = st.get(name).with_context(|| format!("missing tensor {name}"))?.shape()[0];
        if proj != "down" && r0 >= have {
            return Ok(Tensor::zeros((n, d), DType::F32, &dev)?); // padding rows: nothing to load
        }
        let t = stored_tensor(st, cfg, name)?;
        if proj == "down" {
            let t = t.narrow(0, r0, n)?;
            let have = t.dim(1)?;
            return Ok(if have < w { Tensor::cat(&[t, Tensor::zeros((n, w - have), DType::F32, &dev)?], 1)? } else { t });
        }
        let mut out = Vec::new();
        if r0 < have {
            out.push(t.narrow(0, r0, (r0 + n).min(have) - r0)?);
        }
        if r0 + n > have {
            let z0 = r0.max(have);
            out.push(Tensor::zeros((r0 + n - z0, d), DType::F32, &dev)?);
        }
        return Ok(Tensor::cat(&out, 0)?);
    }
    // dense-view parts in order: routed experts, then the shared experts' one tensor
    let mut parts: Vec<(String, usize)> = (0..moe.experts).map(|j| (format!("{p}experts.{j}.{proj}_proj.weight"), ei)).collect();
    if moe.shared > 0 {
        parts.push((format!("{p}shared_experts.{proj}_proj.weight"), moe.shared * ei));
    }
    let raw = |n: &str| canonical_tensor(st, cfg, n);
    if proj == "down" {
        // [d, W]: rows r0..r0+n of every part, side by side, then zero columns to W
        ensure!(r0 + n <= d, "down rows out of range");
        let mut cols: Vec<Tensor> = parts.iter().map(|(nm, _)| Ok(raw(nm)?.narrow(0, r0, n)?)).collect::<Result<_>>()?;
        let have: usize = parts.iter().map(|(_, k)| k).sum();
        if have < w {
            cols.push(Tensor::zeros((n, w - have), DType::F32, &dev)?);
        }
        return Ok(Tensor::cat(&cols, 1)?);
    }
    // gate/up [W, d]: walk the parts that overlap r0..r0+n
    ensure!(r0 + n <= w, "rows out of range");
    let mut out = Vec::new();
    let mut base = 0;
    for (nm, k) in &parts {
        let (a, b) = (r0.max(base), (r0 + n).min(base + k));
        if a < b {
            out.push(raw(nm)?.narrow(0, a - base, b - a)?);
        }
        base += k;
    }
    if r0 + n > base {
        let z0 = r0.max(base);
        out.push(Tensor::zeros((r0 + n - z0, d), DType::F32, &dev)?);
    }
    Ok(Tensor::cat(&out, 0)?)
}

/// A stored tensor as f32 (FP8 blocks dequantised), without any dense-view mapping.
pub fn stored_tensor(st: &candle_core::safetensors::MmapedSafetensors, cfg: &Config, n: &str) -> Result<Tensor> {
    let t = st.load(n, &Device::Cpu).with_context(|| format!("missing tensor {n}"))?;
    if t.dtype() == DType::F8E4M3 {
        return dequant_fp8(st, n, &t, cfg.fp8_block.unwrap_or((128, 128)));
    }
    t.to_dtype(DType::F32).map_err(Into::into)
}

pub fn canonical_tensor(st: &candle_core::safetensors::MmapedSafetensors, cfg: &Config, name: &str) -> Result<Tensor> {
    let dev = Device::Cpu;
    let raw = |n: &str| stored_tensor(st, cfg, n);
    if cfg.vlm.is_some() {
        // Idefics3 keeps the decoder under `model.text_model.`
        let mapped = match name.strip_prefix("model.") {
            Some(rest) if rest.starts_with("layers.") || rest == "embed_tokens.weight" || rest == "norm.weight" => format!("model.text_model.{rest}"),
            _ => name.to_owned(),
        };
        return raw(&mapped);
    }
    let Some(moe) = cfg.moe else { return raw(name) };
    if matches!(cfg.model_type.as_str(), "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2") {
        // dense view, zero-padded to the common width W: dense layers' MLP, or routed experts
        // then shared experts
        let Some(rest) = name.strip_prefix("model.layers.") else { return raw(name) };
        let Some((i, tail)) = rest.split_once('.') else { return raw(name) };
        let li: usize = i.parse().context("layer index")?;
        let p = format!("model.layers.{i}.mlp.");
        let w = cfg.intermediate_size;
        let pad = |t: Tensor, dim: usize| -> Result<Tensor> {
            let have = t.dim(dim)?;
            if have == w {
                return Ok(t);
            }
            ensure!(have < w, "MLP wider than the dense view");
            let mut shape = t.dims().to_vec();
            shape[dim] = w - have;
            Ok(Tensor::cat(&[t, Tensor::zeros(shape, DType::F32, &dev)?], dim)?)
        };
        let moe_part = |proj: &str, dim: usize| -> Result<Tensor> {
            let mut parts: Vec<Tensor> = (0..moe.experts).map(|j| raw(&format!("{p}experts.{j}.{proj}.weight"))).collect::<Result<_>>()?;
            if moe.shared > 0 {
                parts.push(raw(&format!("{p}shared_experts.{proj}.weight"))?);
            }
            pad(Tensor::cat(&parts, dim)?, dim)
        };
        let dense = li < moe.dense_layers;
        return match tail {
            "mlp.gate_proj.weight" if dense => pad(raw(name)?, 0),
            "mlp.up_proj.weight" if dense => pad(raw(name)?, 0),
            "mlp.down_proj.weight" if dense => pad(raw(name)?, 1),
            "mlp.gate_proj.weight" => moe_part("gate_proj", 0),
            "mlp.up_proj.weight" => moe_part("up_proj", 0),
            "mlp.down_proj.weight" => moe_part("down_proj", 1),
            "mlp.router.weight" => raw(&format!("{p}gate.weight")),
            _ => raw(name),
        };
    }
    if cfg.model_type == "qwen3_moe" {
        // dense view of `mlp.experts.{j}.{gate,up,down}_proj` and the router `mlp.gate`
        let Some(rest) = name.strip_prefix("model.layers.") else { return raw(name) };
        let Some((i, tail)) = rest.split_once('.') else { return raw(name) };
        let p = format!("model.layers.{i}.mlp.");
        let stack = |proj: &str, dim: usize| -> Result<Tensor> {
            let parts: Vec<Tensor> = (0..moe.experts).map(|j| raw(&format!("{p}experts.{j}.{proj}.weight"))).collect::<Result<_>>()?;
            Ok(Tensor::cat(&parts, dim)?)
        };
        return match tail {
            "mlp.gate_proj.weight" => stack("gate_proj", 0),
            "mlp.up_proj.weight" => stack("up_proj", 0),
            "mlp.down_proj.weight" => stack("down_proj", 1),
            "mlp.router.weight" => raw(&format!("{p}gate.weight")),
            _ => raw(name),
        };
    }
    let rho = cfg.residual_multiplier.unwrap_or(1.0);
    let layer_part = |n: &str| -> Option<(usize, String)> {
        let rest = n.strip_prefix("model.layers.")?;
        let (i, tail) = rest.split_once('.')?;
        Some((i.parse().ok()?, tail.to_owned()))
    };
    if name == "model.norm.weight" {
        return Ok((raw(name)? / cfg.logits_scaling.unwrap_or(1.0))?);
    }
    let Some((i, tail)) = layer_part(name) else { return raw(name) };
    let p = format!("model.layers.{i}.block_sparse_moe.");
    let (e, ei, d) = (moe.experts, moe.expert_inter, cfg.hidden_size);
    Ok(match tail.as_str() {
        "mlp.gate_proj.weight" => raw(&format!("{p}input_linear.weight"))?.narrow(1, 0, ei)?.reshape((e * ei, d))?,
        "mlp.up_proj.weight" => raw(&format!("{p}input_linear.weight"))?.narrow(1, ei, ei)?.reshape((e * ei, d))?,
        "mlp.down_proj.weight" => (raw(&format!("{p}output_linear.weight"))?.transpose(0, 1)?.contiguous()?.reshape((d, e * ei))? * rho)?,
        "mlp.router.weight" => raw(&format!("{p}router.layer.weight"))?,
        "self_attn.o_proj.weight" => (raw(name)? * rho)?,
        "self_attn.q_proj.weight" => {
            let scale = cfg.attention_multiplier.unwrap_or(1.0 / (cfg.head_dim() as f64).sqrt()) * (cfg.head_dim() as f64).sqrt();
            (raw(name)? * scale)?
        }
        _ => raw(name)?,
    })
}

/// FP8 (e4m3) weight × its block scale grid `{name}_scale_inv` → f32.
fn dequant_fp8(st: &candle_core::safetensors::MmapedSafetensors, name: &str, t: &Tensor, block: (usize, usize)) -> Result<Tensor> {
    let sc = st.load(&format!("{name}_scale_inv"), &Device::Cpu).with_context(|| format!("missing scale for FP8 tensor {name}"))?;
    dequant_fp8_grid(t, &sc, block, name)
}

/// FP8 e4m3 weights × their per-block scale grid (`weight_scale_inv`), as f32.
fn dequant_fp8_grid(t: &Tensor, sc: &Tensor, block: (usize, usize), name: &str) -> Result<Tensor> {
    let w = t.to_dtype(DType::F32)?;
    let (r, c) = w.dims2()?;
    let sc = sc.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let (br, bc) = block;
    ensure!(sc.len() == r.div_ceil(br) && sc.first().is_some_and(|row| row.len() == c.div_ceil(bc)), "FP8 scale grid of {name} does not match its {br}x{bc} blocks");
    let mut m = Vec::with_capacity(r * c);
    for i in 0..r {
        let row = &sc[i / br];
        m.extend((0..c).map(|j| row[j / bc]));
    }
    Ok((w * Tensor::from_vec(m, (r, c), &Device::Cpu)?)?)
}

/// MoE gate weights per expert for normalised inputs `x` `[seq, hidden]` (with the MLP norm
/// gain applied): the top-k router logits, softmax over those k, zero elsewhere (GraniteMoE).
pub fn moe_gates(moe: &Moe, router: &Tensor, x: &Tensor) -> Result<Vec<Vec<f32>>> {
    moe_gates_b(moe, router, None, x)
}

/// [`moe_gates`] with the router's score-correction bias (GLM / DeepSeek `noaux_tc`).
pub fn moe_gates_b(moe: &Moe, router: &Tensor, bias: Option<&Tensor>, x: &Tensor) -> Result<Vec<Vec<f32>>> {
    let logits = x.matmul(&router.t()?)?.to_vec2::<f32>()?;
    if moe.sigmoid {
        let b: Vec<f32> = match bias {
            Some(b) => b.to_vec1::<f32>()?,
            None => vec![0.0; moe.experts],
        };
        return Ok(logits.iter().map(|row| moe_sigmoid_row(moe, row, &b)).collect());
    }
    Ok(logits.iter().map(|row| moe_gate_row(moe, row)).collect())
}

/// GLM / DeepSeek-V3 routing (`noaux_tc`, one group): sigmoid scores; the top-k experts by
/// score + correction bias; their (unbiased) scores normalised to sum 1, × `scale`.
pub fn moe_sigmoid_row(moe: &Moe, row: &[f32], bias: &[f32]) -> Vec<f32> {
    let s: Vec<f64> = row.iter().map(|&v| 1.0 / (1.0 + (-(v as f64)).exp())).collect();
    let choice: Vec<f64> = s.iter().zip(bias).map(|(a, b)| a + *b as f64).collect();
    let ok = moe_eligible(moe, &choice);
    let mut ix: Vec<usize> = (0..row.len()).filter(|&i| ok[i]).collect();
    ix.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
    ix.truncate(moe.top_k);
    let z: f64 = ix.iter().map(|&i| s[i]).sum::<f64>() + 1e-20;
    let mut out = vec![0f32; row.len()];
    for &i in &ix {
        out[i] = (s[i] / z * moe.scale as f64) as f32;
    }
    out
}

/// Gate per column of the dense view: routed expert j's rows get its gate, shared experts and
/// padding get 1 (padding rows are zero anyway).
pub fn moe_gate_columns(moe: &Moe, width: usize, gates: &[f32]) -> Vec<f32> {
    let mut v = vec![1f32; width];
    for (j, w) in gates.iter().enumerate() {
        for c in &mut v[j * moe.expert_inter..((j + 1) * moe.expert_inter).min(width)] {
            *c = *w;
        }
    }
    v
}

/// Top-k softmax of one row of router logits (others 0). Without `norm_topk` (DeepSeek-V2
/// greedy): the softmax over all experts, the top-k probabilities kept, × `scale`.
pub fn moe_gate_row<T: Copy + Into<f64>>(moe: &Moe, row: &[T]) -> Vec<f32> {
    if !moe.norm_topk {
        let m = row.iter().map(|&v| v.into()).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = row.iter().map(|&v| (v.into() - m).exp()).sum();
        let p: Vec<f64> = row.iter().map(|&v| (v.into() - m).exp() / z).collect();
        let ok = moe_eligible(moe, &p);
        let mut ix: Vec<usize> = (0..row.len()).filter(|&i| ok[i]).collect();
        ix.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        ix.truncate(moe.top_k);
        let mut out = vec![0f32; row.len()];
        for &i in &ix {
            out[i] = (p[i] * moe.scale as f64) as f32;
        }
        return out;
    }
    let mut ix: Vec<usize> = (0..row.len()).collect();
    ix.sort_by(|&a, &b| row[b].into().total_cmp(&row[a].into()).then(a.cmp(&b)));
    ix.truncate(moe.top_k);
    let m = ix.iter().map(|&i| row[i].into()).fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = ix.iter().map(|&i| (row[i].into() - m).exp()).sum();
    let mut out = vec![0f32; row.len()];
    for &i in &ix {
        out[i] = ((row[i].into() - m).exp() / z) as f32;
    }
    out
}

pub fn load_public_model(model_id: &str) -> Result<PublicModel> {
    load_model(model_id, true)
}

/// Plaintext reference for models larger than RAM: the client-side parts (tokenizer,
/// embeddings, norms, LM head in f32) stay resident; [`PublicModel::logits_cached`] then loads
/// each layer from the memory-mapped checkpoint per pass (MoE: routed experts only). Peak
/// memory is about one layer plus the head; every token reads the active weights from disk or
/// the page cache. Only `logits_cached` is supported (not `baseline_logits`).
pub fn load_streamed_model(model_id: &str) -> Result<PublicModel> {
    let mut m = load_model(model_id, false)?;
    let st = mmap_weights(&m.files)?;
    let cfg = m.transformer.cfg.clone();
    if m.embed.dtype() != DType::F32 && m.lm_head_is_embed {
        m.embed = m.embed.to_dtype(DType::F32)?;
    }
    if !m.lm_head_is_embed {
        m.lm_head = Some(canonical_tensor(&st, &cfg, "lm_head.weight")?);
    }
    m.stream = Some(std::sync::Arc::new(st));
    Ok(m)
}

/// Rough f32 footprint of a model's weights (checkpoint bytes scaled to 4 bytes per value).
pub fn f32_weight_bytes(model_id: &str) -> Result<u64> {
    let files = fetch_model_files(model_id)?;
    let cfg = load_config(&files)?;
    let stored: u64 = files.weight_files.iter().map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0)).sum();
    Ok(stored * if cfg.fp8_block.is_some() { 4 } else { 2 })
}

/// Client-only load: tokenizer, embeddings (native dtype), norms and q/k/v biases. The
/// layer matrices stay on disk (workers stream them from the signed registry). For 7B this
/// is ≈1 GB instead of ≈28 GB of FP32 layers.
pub fn load_client_model(model_id: &str) -> Result<PublicModel> {
    load_model(model_id, false)
}

/// Load a client-only model (embeddings, norms, biases, routers, MLA client maps, tokenizer)
/// from explicit local files (e.g. a verified thin client bundle downloaded from the registry CDN).
pub fn load_client_model_from_files(model_id: &str, files: ModelFiles) -> Result<PublicModel> {
    load_model_from_files(model_id, files, false)
}

/// Whether a raw checkpoint tensor name is needed by the client (everything else is an outsourced
/// projection/expert matrix that stays exclusively on workers).
pub fn is_client_tensor_name(name: &str) -> bool {
    let base = name.strip_suffix("_scale_inv").unwrap_or(name);
    if matches!(
        base,
        "model.embed_tokens.weight"
            | "model.text_model.embed_tokens.weight"
            | "model.norm.weight"
            | "model.text_model.norm.weight"
    ) {
        return true;
    }
    if base.starts_with("model.vision_model.") || base.starts_with("model.connector.") {
        return true;
    }
    if base.ends_with("layernorm.weight")
        || base.ends_with("q_norm.weight")
        || base.ends_with("k_norm.weight")
        || base.ends_with(".bias")
        || base.ends_with("e_score_correction_bias")
        || base.ends_with("mlp.gate.weight")
        || base.ends_with("mlp.router.weight")
        || base.ends_with("router.layer.weight")
    {
        return true;
    }
    if base.contains("self_attn.q_b_proj.") || base.contains("self_attn.kv_b_proj.") {
        return true;
    }
    false
}

/// Whether a raw checkpoint tensor name is needed by a **lightweight** client using remote
/// DPF-PIR embeddings (`0 B` embedding table on the client: only 1D norms, biases, routers,
/// and small vision/MLA adapters).
pub fn is_lite_client_tensor_name(name: &str) -> bool {
    let base = name.strip_suffix("_scale_inv").unwrap_or(name);
    if matches!(
        base,
        "model.embed_tokens.weight" | "model.text_model.embed_tokens.weight"
    ) {
        return false;
    }
    is_client_tensor_name(name)
}

/// Extract ONLY the ultra-light client tensors (norms, biases, routers; NO `embed_tokens`)
/// into a compact safetensors file (< 1–4 MB on dense 135M–72B models).
pub fn export_lite_client_safetensors(files: &ModelFiles, out_path: &std::path::Path) -> Result<(usize, u64)> {
    let st = mmap_weights(files)?;
    let mut names: Vec<String> = st
        .tensors()
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| is_lite_client_tensor_name(n))
        .collect();
    names.sort();
    names.dedup();
    ensure!(!names.is_empty(), "checkpoint contained no lite client tensors to export");
    let mut views: Vec<(String, safetensors::tensor::TensorView<'_>)> = Vec::with_capacity(names.len());
    for n in &names {
        let v = st.get(n).with_context(|| format!("reading lite client tensor {n}"))?;
        views.push((n.clone(), v));
    }
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = out_path.with_extension("safetensors.tmp");
    safetensors::serialize_to_file(views, None, &tmp).context("writing lite client safetensors bundle")?;
    std::fs::rename(&tmp, out_path)?;
    let bytes = std::fs::metadata(out_path)?.len();
    Ok((names.len(), bytes))
}

/// Export the `embed_tokens` table as a raw row-major little-endian BF16 binary blob
/// (`[vocab_size, hidden_size]`, 2 bytes per element) for zero-copy `mmap` DPF-PIR on workers.
/// Returns `(vocab_size, hidden_size, bytes_written)`.
pub fn export_embed_bf16_raw(files: &ModelFiles, out_path: &std::path::Path) -> Result<(usize, usize, u64)> {
    let cfg = load_config(files)?;
    let st = mmap_weights(files)?;
    let embed_name = if cfg.vlm.is_some() {
        "model.text_model.embed_tokens.weight"
    } else {
        "model.embed_tokens.weight"
    };
    let view = st.get(embed_name).with_context(|| format!("missing {embed_name}"))?;
    let shape = view.shape();
    ensure!(shape.len() == 2, "expected 2D embed_tokens, got {shape:?}");
    let (vocab, hidden) = (shape[0], shape[1]);
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = out_path.with_extension("bf16.tmp");
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        if view.dtype() == safetensors::Dtype::BF16 {
            f.write_all(view.data())?;
        } else {
            let t = st.load(embed_name, &Device::Cpu)?.to_dtype(DType::F32)?;
            let flat = t.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            for &x in &flat {
                let bits = x.to_bits();
                let round = 0x7FFF + ((bits >> 16) & 1);
                let bf = ((bits.wrapping_add(round)) >> 16) as u16;
                f.write_all(&bf.to_le_bytes())?;
            }
        }
        f.flush()?;
    }
    std::fs::rename(&tmp, out_path)?;
    let bytes = std::fs::metadata(out_path)?.len();
    Ok((vocab, hidden, bytes))
}

/// Extract only the client-side tensors from a full checkpoint into a single compact safetensors
/// file, preserving exact native dtypes (BF16/FP8/F32). Cuts 72B client download from ~136 GiB to
/// ~2.4 GiB without losing any precision or privacy.
pub fn export_client_safetensors(files: &ModelFiles, out_path: &std::path::Path) -> Result<(usize, u64)> {
    let st = mmap_weights(files)?;
    let mut names: Vec<String> = st
        .tensors()
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| is_client_tensor_name(n))
        .collect();
    names.sort();
    names.dedup();
    ensure!(!names.is_empty(), "checkpoint contained no client tensors to export");
    let mut views: Vec<(String, safetensors::tensor::TensorView<'_>)> = Vec::with_capacity(names.len());
    for n in &names {
        let v = st.get(n).with_context(|| format!("reading client tensor {n}"))?;
        views.push((n.clone(), v));
    }
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = out_path.with_extension("safetensors.tmp");
    safetensors::serialize_to_file(views, None, &tmp).context("writing client safetensors bundle")?;
    std::fs::rename(&tmp, out_path)?;
    let bytes = std::fs::metadata(out_path)?.len();
    Ok((names.len(), bytes))
}

/// One decoder layer's weights from the memory-mapped checkpoint. `full = false`: only what
/// the client needs (norms, biases, router, MLA expansions). `sparse_moe`: the MoE layers'
/// dense-view gate/up/down are left empty; the streamed reference loads the routed experts it
/// needs on demand instead (`Transformer::mlp_sparse`).
pub fn load_layer(st: &candle_core::safetensors::MmapedSafetensors, cfg: &Config, i: usize, full: bool, sparse_moe: bool) -> Result<LayerWeights> {
    let dev = Device::Cpu;
    let get = |name: &str| -> Result<Tensor> { canonical_tensor(st, cfg, name) };
    let opt = |name: &str| -> Result<Option<Tensor>> {
        match st.get(name) {
            Ok(_) => Ok(Some(get(name)?)),
            Err(_) => Ok(None),
        }
    };
    let empty = || Tensor::zeros((0, 0), DType::F32, &dev);
    let sparse = sparse_moe && cfg.moe.is_some_and(|m| i >= m.dense_layers) && sparse_family(cfg);
    let p = format!("model.layers.{i}.");
    let w = |n: &str| -> Result<Tensor> { if full { get(&format!("{p}{n}")) } else { Ok(empty()?) } };
    // client-only loads keep large bf16 matrices (MLA expansions: ≈15 GB in f32 for GLM-5) in
    // bf16; users convert per use (bf16 -> f32 is exact). Full loads and other dtypes: f32.
    let client = |name: &str| -> Result<Tensor> {
        match st.get(name) {
            Ok(v) if !full && matches!(format!("{:?}", v.dtype()).as_str(), "BF16" | "F8_E4M3") => Ok(st.load(name, &dev)?),
            _ => get(name),
        }
    };
    // the scale grid of a tensor `client` kept in FP8
    let client_scale = |name: &str| -> Result<Option<Tensor>> {
        match st.get(name) {
            Ok(v) if !full && format!("{:?}", v.dtype()) == "F8_E4M3" => Ok(Some(st.load(&format!("{name}_scale_inv"), &dev).with_context(|| format!("missing scale for FP8 tensor {name}"))?)),
            _ => Ok(None),
        }
    };
    let wm = |n: &str| -> Result<Tensor> { if full && !sparse { get(&format!("{p}{n}")) } else { Ok(empty()?) } };
    let (q_bias, k_bias, v_bias) = if cfg.qkv_bias() {
        (
            Some(get(&format!("{p}self_attn.q_proj.bias"))?),
            Some(get(&format!("{p}self_attn.k_proj.bias"))?),
            Some(get(&format!("{p}self_attn.v_proj.bias"))?),
        )
    } else {
        (opt(&format!("{p}self_attn.q_proj.bias"))?, opt(&format!("{p}self_attn.k_proj.bias"))?, opt(&format!("{p}self_attn.v_proj.bias"))?)
    };
    let mla = match cfg.mla {
        Some(m) => Some(MlaWeights {
            q_a: if m.q_lora.is_some() { Some(w("self_attn.q_a_proj.weight")?) } else { None },
            q_a_norm: if m.q_lora.is_some() { Some(get(&format!("{p}self_attn.q_a_layernorm.weight"))?) } else { None },
            // the expansion maps run on the trusted client (public weights, plaintext latents),
            // so the client always loads them; stage 1 (q_a / q_proj, kv_a) runs on workers
            q_b: if m.q_lora.is_some() { client(&format!("{p}self_attn.q_b_proj.weight"))? } else { w("self_attn.q_proj.weight")? },
            kv_a: w("self_attn.kv_a_proj_with_mqa.weight")?,
            kv_a_norm: get(&format!("{p}self_attn.kv_a_layernorm.weight"))?,
            kv_b: client(&format!("{p}self_attn.kv_b_proj.weight"))?,
            q_b_scale: if m.q_lora.is_some() { client_scale(&format!("{p}self_attn.q_b_proj.weight"))? } else { None },
            kv_b_scale: client_scale(&format!("{p}self_attn.kv_b_proj.weight"))?,
            fp8_block: cfg.fp8_block.unwrap_or((128, 128)),
        }),
        None => None,
    };
    let dense_attn = mla.is_none();
    Ok(LayerWeights {
        mla,
        attn_norm: get(&format!("{p}input_layernorm.weight"))?,
        q: if dense_attn { w("self_attn.q_proj.weight")? } else { empty()? },
        k: if dense_attn { w("self_attn.k_proj.weight")? } else { empty()? },
        v: if dense_attn { w("self_attn.v_proj.weight")? } else { empty()? },
        o: w("self_attn.o_proj.weight")?,
        mlp_norm: get(&format!("{p}post_attention_layernorm.weight"))?,
        gate: wm("mlp.gate_proj.weight")?,
        up: wm("mlp.up_proj.weight")?,
        down: wm("mlp.down_proj.weight")?,
        q_bias,
        k_bias,
        v_bias,
        router: match cfg.moe {
            Some(m) if i >= m.dense_layers => Some(get(&format!("{p}mlp.router.weight"))?),
            _ => None,
        },
        router_bias: match cfg.moe {
            Some(m) if i >= m.dense_layers && m.sigmoid => opt(&format!("{p}mlp.gate.e_score_correction_bias"))?,
            _ => None,
        },
        q_norm: opt(&format!("{p}self_attn.q_norm.weight"))?,
        k_norm: opt(&format!("{p}self_attn.k_norm.weight"))?,
    })
}

/// The attention projections of every layer, loaded alone (no MLP / experts) from `files`:
/// stage 1 `[out, hidden]` (`[q | k | v]`, or MLA `[q_a (or q_proj) | kv_a_with_mqa]`) and
/// `o_proj` `[hidden, q_dim]`, in f32. A trusted client (the hosted API) uses them to run
/// attention itself, so the workers compute only the MLP / experts (2 rounds per layer).
pub fn load_attention_projections(files: &ModelFiles, cfg: &Config) -> Result<Vec<(Tensor, Tensor)>> {
    let st = mmap_weights(files)?;
    (0..cfg.num_hidden_layers)
        .map(|i| {
            let get = |n: &str| canonical_tensor(&st, cfg, &format!("model.layers.{i}.{n}"));
            let stage1 = match cfg.mla {
                Some(m) => {
                    let q = if m.q_lora.is_some() { get("self_attn.q_a_proj.weight")? } else { get("self_attn.q_proj.weight")? };
                    Tensor::cat(&[&q, &get("self_attn.kv_a_proj_with_mqa.weight")?], 0)?
                }
                None => Tensor::cat(&[&get("self_attn.q_proj.weight")?, &get("self_attn.k_proj.weight")?, &get("self_attn.v_proj.weight")?], 0)?,
            };
            Ok((stage1.to_dtype(DType::F32)?, get("self_attn.o_proj.weight")?.to_dtype(DType::F32)?))
        })
        .collect()
}

/// Dense MLP projections of the first `layers` layers, as f32 `([gate | up] [2·I, d], down [d, I])`
/// (the layout of `Op::Gu` / `Op::Down`). For the trusted client's local layers.
pub fn load_mlp_projections(files: &ModelFiles, cfg: &Config, layers: usize) -> Result<Vec<(Tensor, Tensor)>> {
    anyhow::ensure!(cfg.moe.is_none(), "local MLP layers are for dense models");
    let st = mmap_weights(files)?;
    (0..layers.min(cfg.num_hidden_layers))
        .map(|i| {
            let get = |n: &str| canonical_tensor(&st, cfg, &format!("model.layers.{i}.{n}"));
            let gu = Tensor::cat(&[&get("mlp.gate_proj.weight")?, &get("mlp.up_proj.weight")?], 0)?;
            Ok((gu.to_dtype(DType::F32)?, get("mlp.down_proj.weight")?.to_dtype(DType::F32)?))
        })
        .collect()
}

/// Attention projections (as [`load_attention_projections`]) of the first `layers` layers only.
pub fn load_attention_projections_k(files: &ModelFiles, cfg: &Config, layers: usize) -> Result<Vec<(Tensor, Tensor)>> {
    anyhow::ensure!(cfg.mla.is_none(), "MLA: use load_attention_projections");
    let st = mmap_weights(files)?;
    (0..layers.min(cfg.num_hidden_layers))
        .map(|i| {
            let get = |n: &str| canonical_tensor(&st, cfg, &format!("model.layers.{i}.{n}"));
            let s1 = Tensor::cat(&[&get("self_attn.q_proj.weight")?, &get("self_attn.k_proj.weight")?, &get("self_attn.v_proj.weight")?], 0)?;
            Ok((s1.to_dtype(DType::F32)?, get("self_attn.o_proj.weight")?.to_dtype(DType::F32)?))
        })
        .collect()
}

/// f32 bytes of one dense layer's projections (attention + MLP).
pub fn layer_f32_bytes(cfg: &Config) -> u64 {
    let d = cfg.hidden_size as u64;
    attention_projection_f32_bytes(cfg) / cfg.num_hidden_layers.max(1) as u64 + 3 * d * cfg.intermediate_size as u64 * 4
}

/// f32 bytes of the attention projections (planning: does the client have RAM for them).
pub fn attention_projection_f32_bytes(cfg: &Config) -> u64 {
    let d = cfg.hidden_size as u64;
    let (stage1, qd) = match cfg.mla {
        Some(m) => ((m.q_lora.unwrap_or(cfg.num_attention_heads * (m.nope + m.rope)) + m.kv_lora + m.rope) as u64, (cfg.num_attention_heads * m.v) as u64),
        None => ((cfg.q_dim() + 2 * cfg.num_key_value_heads * cfg.head_dim()) as u64, cfg.q_dim() as u64),
    };
    cfg.num_hidden_layers as u64 * (stage1 * d + d * qd) * 4
}

/// MoE families whose experts are stored one tensor per expert (`mlp.experts.{j}.*`), so the
/// streamed reference can load just the routed ones.
fn sparse_family(cfg: &Config) -> bool {
    matches!(cfg.model_type.as_str(), "qwen3_moe" | "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2")
}

fn load_model(model_id: &str, full: bool) -> Result<PublicModel> {
    let files = fetch_model_files(model_id)?;
    load_model_from_files(model_id, files, full)
}

/// The model's files if they are ALREADY complete in the local Hugging Face cache (never
/// downloads; `None` if any file is missing). Lets optional features such as a speculative
/// draft use weights the user already has without surprise multi-GB downloads.
pub fn cached_model_files(model_id: &str) -> Option<ModelFiles> {
    let repo = hf_hub::Cache::from_env().model(model_id.to_string());
    let config = repo.get("config.json")?;
    let tokenizer = repo.get("tokenizer.json")?;
    let weight_files = match repo.get("model.safetensors") {
        Some(p) => vec![p],
        None => {
            let index = repo.get("model.safetensors.index.json")?;
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&index).ok()?).ok()?;
            let mut names: Vec<String> = v["weight_map"].as_object()?.values().filter_map(|x| x.as_str().map(str::to_owned)).collect();
            names.sort();
            names.dedup();
            let mut files = Vec::new();
            for n in names {
                if n.contains('/') || n.contains("..") || !n.ends_with(".safetensors") {
                    return None;
                }
                files.push(repo.get(&n)?);
            }
            files
        }
    };
    Some(ModelFiles { config, weights: weight_files.first()?.clone(), weight_files, tokenizer })
}

/// Rough f32 footprint of cached files (checkpoint bytes × 2, as [`f32_weight_bytes`]), no download.
pub fn cached_f32_weight_bytes(files: &ModelFiles) -> u64 {
    let stored: u64 = files.weight_files.iter().map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0)).sum();
    stored * 2
}

/// [`load_public_model`] from files that are already local (see [`cached_model_files`]).
pub fn load_public_model_from_files(model_id: &str, files: ModelFiles) -> Result<PublicModel> {
    load_model_from_files(model_id, files, true)
}

fn load_model_from_files(model_id: &str, files: ModelFiles, full: bool) -> Result<PublicModel> {
    let cfg = load_config(&files)?;
    let st = mmap_weights(&files)?;
    let dev = Device::Cpu;
    let get = |name: &str| -> Result<Tensor> { canonical_tensor(&st, &cfg, name) };
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        layers.push(load_layer(&st, &cfg, i, full, false)?);
    }
    // a client-only load keeps large embedding tables in their stored dtype (bf16),
    // and lightweight DPF-PIR clients omit embed_tokens completely (zero embedding RAM!).
    let embed_name = if cfg.vlm.is_some() { "model.text_model.embed_tokens.weight" } else { "model.embed_tokens.weight" };
    let embed = match st.load(embed_name, &dev) {
        Ok(embed_raw) => {
            if full || embed_raw.elem_count() * 4 <= (1usize << 30) {
                embed_raw.to_dtype(DType::F32)?
            } else {
                embed_raw
            }
        }
        Err(_) if !full => Tensor::zeros((0, 0), DType::F32, &dev)?,
        Err(e) => return Err(e.into()),
    };
    let lm_head_is_embed = embed.elem_count() > 0 && lm_head_name(&cfg, &st) == "model.embed_tokens.weight";
    let lm_head = match lm_head_name(&cfg, &st) {
        "lm_head.weight" if full => Some(get("lm_head.weight")?),
        _ => None,
    };
    let final_norm = get("model.norm.weight")?;
    let tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
    Ok(PublicModel {
        model_id: model_id.to_string(),
        files,
        transformer: Transformer { cfg, layers },
        embed,
        final_norm,
        lm_head,
        lm_head_is_embed,
        tokenizer,
        weights_loaded: full,
        stream: None,
    })
}

impl PublicModel {
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            bail!("input produced no tokens");
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, false).unwrap_or_else(|_| "<?>".into())
    }

    /// Whether this client holds the embedding table locally (false in lightweight DPF-PIR mode).
    pub fn has_local_embeddings(&self) -> bool {
        self.embed.elem_count() > 0
    }

    /// Plain (untransformed) input embeddings `[seq, hidden]`.
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let idx = Tensor::new(ids, &Device::Cpu)?;
        let e = self.embed.index_select(&idx, 0)?.to_dtype(DType::F32)?;
        Ok(match self.transformer.cfg.embedding_multiplier {
            Some(m) => (e * m)?,
            None => e,
        })
    }

    /// Input embeddings with image placeholders replaced (VLM): every `<image>` token's row is
    /// taken, in order, from `image` `[n_image_tokens, hidden]` (computed on the client).
    pub fn embed_ids_with_image(&self, ids: &[u32], image: Option<&Tensor>) -> Result<Tensor> {
        let e = self.embed_ids(ids)?;
        let (Some(img), Some(vlm)) = (image, self.transformer.cfg.vlm.as_ref()) else { return Ok(e) };
        let rows = img.to_vec2::<f32>()?;
        let mut out = e.to_vec2::<f32>()?;
        let mut next = 0;
        for (i, id) in ids.iter().enumerate() {
            if *id == vlm.image_token_id {
                anyhow::ensure!(next < rows.len(), "more <image> tokens than image embeddings");
                out[i] = rows[next].clone();
                next += 1;
            }
        }
        anyhow::ensure!(next == rows.len(), "the prompt has {next} <image> tokens for {} image embeddings", rows.len());
        let d = out[0].len();
        Ok(Tensor::from_vec(out.concat(), (ids.len(), d), &Device::Cpu)?)
    }

    /// The client-side vision tower of a VLM (loaded on demand: the decoder-only paths never need it).
    pub fn load_vision(&self) -> Result<crate::vision::VisionEncoder> {
        let cfg = self.transformer.cfg.vlm.clone().context("not a vision-language model")?;
        let st = mmap_weights(&self.files)?;
        crate::vision::VisionEncoder::load(&st, cfg)
    }

    /// Final norm + tied LM head applied to a (plain) residual stream `[seq, hidden]`.
    pub fn logits_from_hidden(&self, h: &Tensor) -> Result<Tensor> {
        let n = rms_norm(h, &self.final_norm, self.transformer.cfg.rms_norm_eps)?;
        let head = match (&self.lm_head, self.lm_head_is_embed) {
            (Some(h), _) => h,
            (None, true) => &self.embed,
            (None, false) => bail!("untied LM head was not loaded (client-only model)"),
        };
        Ok(n.matmul(&head.t()?)?)
    }

    /// Incremental inference with a plaintext KV cache: logits `[ids.len(), vocab]`.
    pub fn logits_cached(&self, ids: &[u32], cache: &mut KvCache) -> Result<Tensor> {
        let x = self.embed_ids(ids)?;
        let h = match &self.stream {
            Some(st) => {
                let cfg = &self.transformer.cfg;
                self.transformer.forward_cached_with(&x, cache, &mut |li| Ok(std::borrow::Cow::Owned(load_layer(st, cfg, li, true, true)?)), Some(st))?
            }
            None => self.transformer.forward_cached(&x, cache)?,
        };
        self.logits_from_hidden(&h)
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.transformer.layers.len())
    }

    /// Ordinary inference: token ids -> logits `[seq, vocab]`.
    pub fn baseline_logits(&self, ids: &[u32]) -> Result<Tensor> {
        let x = self.embed_ids(ids)?;
        let h = self.transformer.forward_hidden(&x)?;
        self.logits_from_hidden(&h)
    }
}

pub fn rms_norm(x: &Tensor, g: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    let n = x.broadcast_div(&(ms + eps)?.sqrt()?)?;
    Ok(n.broadcast_mul(g)?)
}

/// Interleaved RoPE (DeepSeek / GLM-5): pairs (x0,x1),(x2,x3),… rotated by one frequency each.
/// Output in HF's layout: [x_even·cos − x_odd·sin, x_odd·cos + x_even·sin] (a fixed permutation of
/// the interleaved result, the same for q and k, so attention scores are unchanged).
fn rope_interleaved(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let r = x.dim(D::Minus1)?;
    let half = r / 2;
    let mut shape = x.dims().to_vec();
    let last = shape.len() - 1;
    shape[last] = half;
    shape.push(2);
    let pairs = x.reshape(shape)?;
    let x1 = pairs.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
    let x2 = pairs.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;
    let c = cos.narrow(D::Minus1, 0, half)?;
    let s = sin.narrow(D::Minus1, 0, half)?;
    let a = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
    let b = (x2.broadcast_mul(&c)? + x1.broadcast_mul(&s)?)?;
    Ok(Tensor::cat(&[&a, &b], D::Minus1)?)
}

/// Qwen3 per-head RMSNorm of q or k (`[heads, seq, head_dim]`); identity without a gain.
fn head_norm(x: &Tensor, g: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    match g {
        Some(g) => rms_norm(x, g, eps),
        None => Ok(x.clone()),
    }
}

fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?)?)
}

fn linear_b(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = linear(x, w)?;
    Ok(match b {
        Some(b) => y.broadcast_add(b)?,
        None => y,
    })
}

/// RoPE tables (non-interleaved, "rotate_half" layout) `[seq, head_dim]`.
pub fn rope_tables(cfg: &Config, seq: usize) -> Result<(Tensor, Tensor)> {
    // tables over the rotated dims only (partial RoPE: the rest of each head passes through)
    let hd = cfg.rotary_dim();
    let half = hd / 2;
    let inv = cfg.rope_inv();
    let f = cfg.rope_cos_factor();
    let mut cos = vec![0f32; seq * hd];
    let mut sin = vec![0f32; seq * hd];
    for p in 0..seq {
        for i in 0..half {
            let a = p as f64 * inv[i];
            let (s, c) = a.sin_cos();
            for j in [i, i + half] {
                cos[p * hd + j] = (c * f) as f32;
                sin[p * hd + j] = (s * f) as f32;
            }
        }
    }
    Ok((
        Tensor::from_vec(cos, (seq, hd), &Device::Cpu)?,
        Tensor::from_vec(sin, (seq, hd), &Device::Cpu)?,
    ))
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    // x: [heads, seq, head_dim]; the tables cover the first `rot` dims (partial RoPE)
    let rot = cos.dim(D::Minus1)?;
    if rot < x.dim(D::Minus1)? {
        let pass = x.narrow(D::Minus1, rot, x.dim(D::Minus1)? - rot)?;
        let r = apply_rope(&x.narrow(D::Minus1, 0, rot)?.contiguous()?, cos, sin)?;
        return Ok(Tensor::cat(&[&r, &pass], D::Minus1)?);
    }
    let hd = x.dim(D::Minus1)?;
    let half = hd / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    Ok((x.broadcast_mul(cos)? + rot.broadcast_mul(sin)?)?)
}

/// Plaintext KV cache for incremental decoding (`Transformer::forward_cached`).
/// Used by the trusted client only (e.g. a local speculative-decoding draft model).
/// `k[l]`/`v[l]`: `[kv_heads, len, head_dim]`.
#[derive(Clone)]
pub struct KvCache {
    k: Vec<Option<Tensor>>,
    v: Vec<Option<Tensor>>,
    len: usize,
}

impl KvCache {
    pub fn new(layers: usize) -> Self {
        Self { k: vec![None; layers], v: vec![None; layers], len: 0 }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Drop positions `len..` (rejected speculative tokens). No recomputation.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len >= self.len {
            return Ok(());
        }
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            if let Some(x) = t.take() {
                *t = if len == 0 { None } else { Some(x.narrow(1, 0, len)?.contiguous()?) };
            }
        }
        self.len = len;
        Ok(())
    }
}

/// RoPE tables for positions `start..start+n`.
fn rope_tables_at(cfg: &Config, start: usize, n: usize) -> Result<(Tensor, Tensor)> {
    let (cos, sin) = rope_tables(cfg, start + n)?;
    Ok((cos.narrow(0, start, n)?, sin.narrow(0, start, n)?))
}

pub struct Ctx {
    cos: Tensor,
    sin: Tensor,
    mask: Tensor,
    kv_index: Tensor,
}

impl Transformer {
    pub fn ctx(&self, seq: usize) -> Result<Ctx> {
        let (cos, sin) = rope_tables(&self.cfg, seq)?;
        let mut m = vec![0f32; seq * seq];
        for i in 0..seq {
            for j in (i + 1)..seq {
                m[i * seq + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (seq, seq), &Device::Cpu)?;
        let rep = self.cfg.n_rep();
        let idx: Vec<u32> = (0..self.cfg.num_attention_heads).map(|h| (h / rep) as u32).collect();
        let kv_index = Tensor::new(idx.as_slice(), &Device::Cpu)?;
        Ok(Ctx { cos, sin, mask, kv_index })
    }

    /// MLA: q, k `[heads, n, nope+rope]` (RoPE applied) and v `[heads, n, v]` for `n` new positions
    /// (`cos`/`sin` for those positions).
    pub fn mla_qkv(&self, m: &MlaWeights, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let cfg = &self.cfg;
        let d = cfg.mla.context("not an MLA model")?;
        let (n, _) = x.dims2()?;
        let (h, eps) = (cfg.num_attention_heads, cfg.rms_norm_eps);
        let qr = match (&m.q_a, &m.q_a_norm) {
            (Some(a), Some(g)) => rms_norm(&linear(x, a)?, g, eps)?,
            _ => x.clone(),
        };
        let q = linear(&qr, &m.q_b_f32()?)?.reshape((n, h, d.nope + d.rope))?.transpose(0, 1)?.contiguous()?;
        let kva = linear(x, &m.kv_a)?;
        let c = rms_norm(&kva.narrow(1, 0, d.kv_lora)?.contiguous()?, &m.kv_a_norm, eps)?;
        let krot = rope_interleaved(&kva.narrow(1, d.kv_lora, d.rope)?.contiguous()?.unsqueeze(0)?, cos, sin)?;
        let kv = linear(&c, &m.kv_b_f32()?)?.reshape((n, h, d.nope + d.v))?.transpose(0, 1)?.contiguous()?;
        let qrot = rope_interleaved(&q.narrow(2, d.nope, d.rope)?.contiguous()?, cos, sin)?;
        let q = Tensor::cat(&[&q.narrow(2, 0, d.nope)?, &qrot], 2)?.contiguous()?;
        let k = Tensor::cat(&[&kv.narrow(2, 0, d.nope)?, &krot.broadcast_as((h, n, d.rope))?.contiguous()?], 2)?.contiguous()?;
        let v = kv.narrow(2, d.nope, d.v)?.contiguous()?;
        Ok((q, k, v))
    }

    /// Attention sub-block (input: already-normalised hidden states `[seq, hidden]`).
    pub fn attention(&self, l: &LayerWeights, x: &Tensor, c: &Ctx) -> Result<Tensor> {
        let cfg = &self.cfg;
        if let (Some(m), Some(d)) = (&l.mla, cfg.mla) {
            let (seq, _) = x.dims2()?;
            let (q, k, v) = self.mla_qkv(m, x, &c.cos, &c.sin)?;
            let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * cfg.mla_scale())?;
            let p = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&c.mask)?)?;
            let out = p.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((seq, cfg.num_attention_heads * d.v))?;
            return linear(&out, &l.o);
        }
        let (seq, _) = x.dims2()?;
        let hd = cfg.head_dim();
        let q = linear_b(x, &l.q, l.q_bias.as_ref())?
            .reshape((seq, cfg.num_attention_heads, hd))?
            .transpose(0, 1)?
            .contiguous()?;
        let k = linear_b(x, &l.k, l.k_bias.as_ref())?
            .reshape((seq, cfg.num_key_value_heads, hd))?
            .transpose(0, 1)?
            .contiguous()?;
        let v = linear_b(x, &l.v, l.v_bias.as_ref())?
            .reshape((seq, cfg.num_key_value_heads, hd))?
            .transpose(0, 1)?
            .contiguous()?;
        let q = apply_rope(&head_norm(&q, l.q_norm.as_ref(), cfg.rms_norm_eps)?, &c.cos, &c.sin)?;
        let k = apply_rope(&head_norm(&k, l.k_norm.as_ref(), cfg.rms_norm_eps)?, &c.cos, &c.sin)?;
        let k = k.index_select(&c.kv_index, 0)?;
        let v = v.index_select(&c.kv_index, 0)?.contiguous()?;
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (hd as f64).sqrt())?;
        let scores = scores.broadcast_add(&c.mask)?;
        let p = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = p.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((seq, cfg.num_attention_heads * hd))?;
        linear(&out, &l.o)
    }

    /// MLP sub-block (input: already-normalised hidden states).
    pub fn mlp(&self, l: &LayerWeights, x: &Tensor) -> Result<Tensor> {
        let g = linear(x, &l.gate)?.silu()?;
        let u = linear(x, &l.up)?;
        let a = (g * u)?;
        let a = match (&self.cfg.moe, &l.router) {
            (Some(moe), Some(router)) => {
                // option B: every expert computed, gated by the router's top-k softmax
                let (seq, _) = x.dims2()?;
                let gates = moe_gates_b(moe, router, l.router_bias.as_ref(), x)?;
                let width = self.cfg.intermediate_size;
                let flat: Vec<f32> = gates.iter().flat_map(|row| moe_gate_columns(moe, width, row)).collect();
                (a * Tensor::from_vec(flat, (seq, width), &Device::Cpu)?)?
            }
            _ => a,
        };
        linear(&a, &l.down)
    }

    /// MoE MLP computing only the routed experts (loaded on demand from `st`) and the shared
    /// experts. Equal to [`Self::mlp`] on the dense view up to f32 summation order: unrouted
    /// experts have gate 0 there.
    pub fn mlp_sparse(&self, st: &candle_core::safetensors::MmapedSafetensors, li: usize, l: &LayerWeights, x: &Tensor) -> Result<Tensor> {
        let moe = self.cfg.moe.context("mlp_sparse: not an MoE model")?;
        let router = l.router.as_ref().context("mlp_sparse: no router")?;
        let gates = moe_gates_b(&moe, router, l.router_bias.as_ref(), x)?;
        let (seq, d) = x.dims2()?;
        let p = format!("model.layers.{li}.mlp.");
        let ffn = |pre: &str| -> Result<Tensor> {
            let w = |n: &str| canonical_tensor(st, &self.cfg, &format!("{p}{pre}.{n}.weight"));
            let g = linear(x, &w("gate_proj")?)?.silu()?;
            let u = linear(x, &w("up_proj")?)?;
            linear(&(g * u)?, &w("down_proj")?)
        };
        let mut y = Tensor::zeros((seq, d), DType::F32, &Device::Cpu)?;
        for j in 0..moe.experts {
            let col: Vec<f32> = gates.iter().map(|row| row[j]).collect();
            if col.iter().all(|g| *g == 0.0) {
                continue;
            }
            let gt = Tensor::from_vec(col, (seq, 1), &Device::Cpu)?;
            y = (y + ffn(&format!("experts.{j}"))?.broadcast_mul(&gt)?)?;
        }
        if moe.shared > 0 {
            y = (y + ffn("shared_experts")?)?;
        }
        Ok(y)
    }

    pub fn layer(&self, l: &LayerWeights, h: &Tensor, c: &Ctx) -> Result<Tensor> {
        let eps = self.cfg.rms_norm_eps;
        let h = (h + self.attention(l, &rms_norm(h, &l.attn_norm, eps)?, c)?)?;
        Ok((&h + self.mlp(l, &rms_norm(&h, &l.mlp_norm, eps)?)?)?)
    }

    /// Incremental decoder stack: embeddings `[n, hidden]` for positions
    /// `cache.len()..cache.len()+n` -> final residual stream `[n, hidden]`; appends to `cache`.
    /// Matches `forward_hidden` on the full sequence (tested).
    pub fn forward_cached(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        self.forward_cached_with(x, cache, &mut |li| Ok(std::borrow::Cow::Borrowed(&self.layers[li])), None)
    }

    /// [`Self::forward_cached`] with the layers supplied by `layer` (e.g. loaded one at a time
    /// from the memory-mapped checkpoint and dropped after use). With `experts`, MoE layers
    /// loaded with `sparse_moe` compute only the routed experts ([`Self::mlp_sparse`]).
    pub fn forward_cached_with<'s>(
        &'s self,
        x: &Tensor,
        cache: &mut KvCache,
        layer: &mut dyn FnMut(usize) -> Result<std::borrow::Cow<'s, LayerWeights>>,
        experts: Option<&candle_core::safetensors::MmapedSafetensors>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (n, hidden) = x.dims2()?;
        if hidden != cfg.hidden_size || cache.k.len() != cfg.num_hidden_layers {
            bail!("forward_cached: shape mismatch");
        }
        let start = cache.len;
        let total = start + n;
        cfg.check_context(total)?;
        let (cos, sin) = rope_tables_at(cfg, start, n)?;
        let mut m = vec![0f32; n * total];
        for i in 0..n {
            for j in (start + i + 1)..total {
                m[i * total + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (n, total), &Device::Cpu)?;
        let rep = cfg.n_rep();
        let idx: Vec<u32> = (0..cfg.num_attention_heads).map(|h| (h / rep) as u32).collect();
        let kv_index = Tensor::new(idx.as_slice(), &Device::Cpu)?;
        let hd = cfg.head_dim();
        let eps = cfg.rms_norm_eps;
        let mut h = x.clone();
        let mlp = |li: usize, l: &LayerWeights, x: &Tensor| -> Result<Tensor> {
            match experts {
                Some(st) if l.router.is_some() && l.gate.elem_count() == 0 => self.mlp_sparse(st, li, l, x),
                _ => self.mlp(l, x),
            }
        };
        for li in 0..cfg.num_hidden_layers {
            let l = layer(li)?;
            let l: &LayerWeights = &l;
            let xn = rms_norm(&h, &l.attn_norm, eps)?;
            if let (Some(m), Some(d)) = (&l.mla, cfg.mla) {
                let (q, k, v) = self.mla_qkv(m, &xn, &cos, &sin)?;
                let k = match &cache.k[li] {
                    Some(p) => Tensor::cat(&[p, &k], 1)?,
                    None => k,
                };
                let v = match &cache.v[li] {
                    Some(p) => Tensor::cat(&[p, &v], 1)?,
                    None => v,
                };
                cache.k[li] = Some(k.clone());
                cache.v[li] = Some(v.clone());
                let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * cfg.mla_scale())?;
                let p = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
                let out = p.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, cfg.num_attention_heads * d.v))?;
                h = (h + linear(&out, &l.o)?)?;
                h = (&h + mlp(li, l, &rms_norm(&h, &l.mlp_norm, eps)?)?)?;
                continue;
            }
            let heads = |w: &Tensor, b: Option<&Tensor>, nh: usize| -> Result<Tensor> {
                Ok(linear_b(&xn, w, b)?.reshape((n, nh, hd))?.transpose(0, 1)?.contiguous()?)
            };
            let q = apply_rope(&head_norm(&heads(&l.q, l.q_bias.as_ref(), cfg.num_attention_heads)?, l.q_norm.as_ref(), eps)?, &cos, &sin)?;
            let k = apply_rope(&head_norm(&heads(&l.k, l.k_bias.as_ref(), cfg.num_key_value_heads)?, l.k_norm.as_ref(), eps)?, &cos, &sin)?;
            let v = heads(&l.v, l.v_bias.as_ref(), cfg.num_key_value_heads)?;
            let k = match &cache.k[li] {
                Some(p) => Tensor::cat(&[p, &k], 1)?,
                None => k,
            };
            let v = match &cache.v[li] {
                Some(p) => Tensor::cat(&[p, &v], 1)?,
                None => v,
            };
            cache.k[li] = Some(k.clone());
            cache.v[li] = Some(v.clone());
            let kr = k.index_select(&kv_index, 0)?;
            let vr = v.index_select(&kv_index, 0)?.contiguous()?;
            let scores = (q.matmul(&kr.transpose(1, 2)?.contiguous()?)? / (hd as f64).sqrt())?;
            let p = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
            let out = p.matmul(&vr)?.transpose(0, 1)?.contiguous()?.reshape((n, cfg.num_attention_heads * hd))?;
            h = (h + linear(&out, &l.o)?)?;
            h = (&h + mlp(li, l, &rms_norm(&h, &l.mlp_norm, eps)?)?)?;
        }
        cache.len = total;
        Ok(h)
    }

    /// Full decoder stack: input embeddings `[seq, hidden]` -> final residual stream
    /// `[seq, hidden]` (before the final norm).
    pub fn forward_hidden(&self, x: &Tensor) -> Result<Tensor> {
        let (seq, hidden) = x.dims2()?;
        if hidden != self.cfg.hidden_size {
            bail!("hidden size mismatch: {hidden} vs {}", self.cfg.hidden_size);
        }
        self.cfg.check_context(seq)?;
        let c = self.ctx(seq)?;
        let mut h = x.clone();
        for l in &self.layers {
            h = self.layer(l, &h, &c)?;
        }
        Ok(h)
    }

    pub fn param_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| l.named().into_iter().map(|(_, t)| t.elem_count()))
            .sum()
    }

    pub fn named_tensors(&self) -> BTreeMap<String, &Tensor> {
        let mut m = BTreeMap::new();
        for (i, l) in self.layers.iter().enumerate() {
            for (n, t) in l.named() {
                m.insert(format!("model.layers.{i}.{n}"), t);
            }
        }
        m
    }
}

/// Helpers to move between candle tensors and plain f32 vectors.
pub fn to_vec2(t: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_dtype(DType::F32)?.to_vec2::<f32>()?)
}

pub fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    idx.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, row[i as usize])).collect()
}

pub fn softmax(row: &[f32]) -> Vec<f32> {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = row.iter().map(|&x| ((x - m) as f64).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|x| (x / s) as f32).collect()
}

#[cfg(test)]
mod yarn_tests {
    use super::*;

    /// DeepSeek-V2-Lite's YaRN parameters against transformers 5.24 (`ROPE_INIT_FUNCTIONS["yarn"]`,
    /// `yarn_apply_mscale`): inverse frequencies, cos/sin factor and the MLA softmax scale.
    #[test]
    fn yarn_matches_transformers_deepseek_v2_lite() {
        let y = Yarn { factor: 40.0, beta_fast: 32.0, beta_slow: 1.0, original_max: 4096.0, mscale: 0.707, mscale_all_dim: 0.707, attention_factor: None };
        let want: [f64; 32] = [1.0,0.7498942017555237,0.5623413324356079,0.4216965138912201,0.3162277638912201,0.23713736236095428,0.17782793939113617,0.1333521455526352,0.10000000149011612,0.07498941570520401,0.05623412877321243,0.039006926119327545,0.026879360899329185,0.01837814413011074,0.012447956018149853,0.0083345090970397,0.005500000435858965,0.0035619973205029964,0.002249365206807852,0.0013705134624615312,0.0007905694073997438,0.0004149904125370085,0.00017782794020604342,0.00003333803397254087,0.00002499999936844688,0.000018747354260995053,0.000014058532542549074,0.000010542412383074407,0.000007905694474175107,0.000005928434347879374,0.000004445698323252145,0.0000033338035336782923];
        let got = y.inv_freq(64, 10000.0);
        assert_eq!(got.len(), 32);
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-6 * w.abs(), "inv_freq[{i}] {g} vs {w}");
        }
        assert!((y.cos_factor() - 1.0).abs() < 1e-12);
        let scale = (1.0 / 192f64.sqrt()) * y.softmax_factor();
        assert!((scale - 0.1147213867929261).abs() < 1e-12, "{scale}");
        // without mscale/mscale_all_dim the cos factor is 0.1 ln(factor) + 1 and the softmax is unscaled
        let z = Yarn { mscale: 0.0, mscale_all_dim: 0.0, ..y };
        assert!((z.cos_factor() - (0.1 * 40f64.ln() + 1.0)).abs() < 1e-12);
        assert_eq!(z.softmax_factor(), 1.0);
    }

    #[test]
    fn group_limited_routing_keeps_only_the_best_groups() {
        let moe = Moe { experts: 8, top_k: 2, expert_inter: 1, shared: 0, dense_layers: 0, sigmoid: false, scale: 1.0, norm_topk: false, n_group: 4, topk_group: 1 };
        // group 2 (experts 4,5) holds the single best expert; group 0 has the 2nd and 3rd best
        let logits = [3.0f32, 2.9, 0.0, 0.0, 4.0, -5.0, 0.0, 0.0];
        let g = moe_gate_row(&moe, &logits);
        assert!(g[4] > 0.0 && g[5] > 0.0, "{g:?}");
        assert!(g.iter().enumerate().all(|(i, v)| (i == 4 || i == 5) == (*v > 0.0)), "{g:?}");
    }

    #[test]
    fn client_tensor_filter_keeps_client_side_only() {
        // Must keep embeddings, 1D norms, biases, routers, MLA client maps, vision tower
        for keep in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.27.post_attention_layernorm.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.mlp.gate.e_score_correction_bias",
            "model.layers.0.self_attn.q_a_layernorm.weight",
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.vision_model.embeddings.patch_embedding.weight",
        ] {
            assert!(is_client_tensor_name(keep), "expected client tensor to be kept: {keep}");
        }
        // Must exclude large worker-side linear projection matrices
        for drop_name in [
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.3.mlp.experts.0.gate_proj.weight",
            "model.layers.3.mlp.experts.12.down_proj.weight",
            "model.layers.3.mlp.shared_experts.up_proj.weight",
        ] {
            assert!(!is_client_tensor_name(drop_name), "expected worker tensor to be excluded: {drop_name}");
        }
    }
}
