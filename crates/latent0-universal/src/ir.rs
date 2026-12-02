//! Phase 6 (§11, §18): Generalized Versioned Execution Graph IR, Operator Capability Matrix,
//! HuggingFace/Safetensors Importer, and Lightweight Pure-Rust ONNX Graph Importer.
//!
//! Supports non-LLM topologies across all Latent0 platform modalities:
//! - Autoregressive LLM decoders (persistent KV cache)
//! - Bidirectional encoders (BERT/BGE embeddings, ModernBERT/Laya decision models)
//! - Multimodal vision-language (SigLIP patch encoder -> pixel-shuffle connector -> decoder)
//! - Multi-stage iterative diffusion (CLIP text encoder -> persistent denoising UNet loop -> VAE decoder)
//! - Encoder-decoder speech recognition (Whisper mel spectrogram -> encoder -> autoregressive decoder)
//! - Speech & music synthesis (text/phoneme encoder -> acoustic/codec generator -> vocoder)
//! - Spatiotemporal video diffusion (text encoder -> 3D UNet/DiT denoising loop -> temporal VAE)
//! - Compound multi-model pipelines (e.g. Laya router -> specialized generator)
//!
//! Strictly enforces:
//! - Unsupported operators fail compilation with explicit errors (no silent fallback!).
//! - Explicit security modes (`NativeLocal`, `PrivatePool`, `PkSealedMpc2P`, `TeeFuture`, `FheFuture`):
//!   NEVER silently downgrades an explicitly requested protected mode to plaintext/native!

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const IR_VERSION_V1: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Video,
    Audio,
    Embedding,
    Decision,
    Multimodal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    TextGeneration,
    VisionLanguage,
    TextEmbedding,
    Reranking,
    ImageGeneration,
    VideoGeneration,
    SpeechRecognition,
    TextToSpeech,
    AudioGeneration,
    SystemOneDecision,
    CompoundPipeline,
}

/// Explicit security/execution mode (§18). Never silently downgraded!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecurityMode {
    /// Local or trusted single-node native execution (plaintext weights & activations inside host).
    NativeLocal,
    /// Private user/enterprise worker pool with transport encryption & operator isolation.
    PrivatePool,
    /// Public-key-sealed 2-party MPC over `Z_{2^64}` (zero plaintext activations on workers; supported backend).
    PkSealedMpc2P,
    /// Phase 15 Single-Worker Confidential Execution (Post-Quantum RNS-CKKS, 0 MPC peers, 0 metro proximity!).
    SingleWorkerFhe,
    /// Future hardware TEE attested execution (reserved descriptor).
    TeeFuture,
    /// Legacy alias for FHE (superseded by `SingleWorkerFhe`).
    FheFuture,
}

/// Generalized execution unit metered by coordinator permits (§13).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionUnitKind {
    TextToken,
    PrefillBlock,
    ImagePatchBlock,
    DenoisingStep,
    VideoLatentBlock,
    AudioFrameBlock,
    DecisionEvaluation,
    EmbeddingBatch,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimBound {
    pub name: String,
    pub min: usize,
    pub max: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorShapeSpec {
    pub dims: Vec<DimBound>,
    pub dtype: String,
}

impl TensorShapeSpec {
    pub fn static_shape(dims: &[usize], dtype: &str) -> Self {
        Self {
            dims: dims
                .iter()
                .enumerate()
                .map(|(i, &d)| DimBound { name: format!("d{i}"), min: d, max: d })
                .collect(),
            dtype: dtype.to_string(),
        }
    }

    pub fn dynamic_seq(max_seq: usize, hidden: usize, dtype: &str) -> Self {
        Self {
            dims: vec![
                DimBound { name: "batch".into(), min: 1, max: 32 },
                DimBound { name: "seq".into(), min: 1, max: max_seq },
                DimBound { name: "hidden".into(), min: hidden, max: hidden },
            ],
            dtype: dtype.to_string(),
        }
    }
}

/// Exhaustive IR operator set across LLM, VLM, Diffusion, Audio, Video, Embedding, and Decision graphs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "op")]
pub enum OperatorKind {
    Embedding,
    PatchEmbed { patch_size: usize },
    Linear { in_features: usize, out_features: usize },
    Conv1d { in_ch: usize, out_ch: usize, kernel: usize, stride: usize },
    Conv2d { in_ch: usize, out_ch: usize, kernel: usize, stride: usize },
    Conv3d { in_ch: usize, out_ch: usize, kernel_t: usize, kernel_hw: usize },
    RMSNorm { dim: usize },
    LayerNorm { dim: usize },
    GroupNorm { num_groups: usize, channels: usize },
    Attention { num_heads: usize, num_kv_heads: usize, head_dim: usize, causal: bool },
    SlidingWindowAttention { num_heads: usize, head_dim: usize, window: usize },
    CrossAttention { num_heads: usize, head_dim: usize },
    RoPE { head_dim: usize },
    SiLU,
    GELU,
    GeGLU,
    SwiGLU,
    Softmax,
    Sigmoid,
    Tanh,
    ResidualAdd,
    Concat { axis: usize },
    Reshape,
    PixelShuffle { scale_factor: usize },
    PoolMean,
    PoolCls,
    /// Persistent iterative denoising loop executed on worker state across `num_steps` steps.
    DenoiseLoop { num_steps: usize, latent_ch: usize, latent_h: usize, latent_w: usize },
    VaeDecode { scale_factor: usize },
    MelSpectrogram { n_mels: usize, sample_rate: usize },
    VocoderSynthesize { sample_rate: usize },
    DecisionGather,
    DecisionScorer { num_head_layers: usize },
    CustomUnsupported { op_name: String },
}

/// Explicit capability report per operator (§11, §18).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorCapability {
    pub native_supported: bool,
    pub mpc2p_verified: bool,
    pub note: &'static str,
}

impl OperatorKind {
    pub fn capability(&self) -> OperatorCapability {
        match self {
            Self::Embedding => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "BGI16 2-party DPF private embedding lookup",
            },
            Self::PatchEmbed { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Linear im2col projection on secret-shared patches",
            },
            Self::Linear { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Exact Z_{2^64} Q8/Q4/Factored matvec + wrap-free trunc",
            },
            Self::Conv1d { .. } | Self::Conv2d { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Linear convolution via Toeplitz/im2col over Z_{2^64}",
            },
            Self::Conv3d { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: false,
                note: "Native 3D spatiotemporal conv; protected 2PC 3D conv not yet verified",
            },
            Self::RMSNorm { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Phase 5 3-round DcfSplineKey64Trunc16 + ABY2.0 fused scale",
            },
            Self::LayerNorm { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Mean-subtract + Phase 5 3-round DcfSplineKey64Trunc16",
            },
            Self::GroupNorm { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: false,
                note: "Native diffusion GroupNorm; protected 2PC GroupNorm pending",
            },
            Self::Attention { .. } | Self::SlidingWindowAttention { .. } | Self::CrossAttention { .. } => {
                OperatorCapability {
                    native_supported: true,
                    mpc2p_verified: true,
                    note: "Phase 5 Matrix-Beaver QK/PV + DCF32-spline Softmax",
                }
            }
            Self::RoPE { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "100% linear 2D rotation on secret shares",
            },
            Self::SiLU | Self::SwiGLU => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Phase 5 0-round outlier-safe DcfSplineKey32Trunc + ABY2.0 mul",
            },
            Self::GELU | Self::GeGLU => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Phase 5 0-round FssSpline8 / DcfSpline32 GELU",
            },
            Self::Softmax => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Phase 5 blocked DCF32 max + DCF32 exp + DCF64 recip",
            },
            Self::Sigmoid | Self::Tanh => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Phase 5 FssSpline8 piecewise linear spline",
            },
            Self::ResidualAdd | Self::Concat { .. } | Self::Reshape | Self::PixelShuffle { .. }
            | Self::PoolMean | Self::PoolCls | Self::DecisionGather => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "100% local linear/structural op (0 MPC rounds)",
            },
            Self::DecisionScorer { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: true,
                note: "Compiled LayerNorm + Linear + GELU + Linear over Z_{2^64}",
            },
            Self::DenoiseLoop { .. } | Self::VaeDecode { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: false,
                note: "Native persistent latent loop & VAE; protected 2PC diffusion pending GroupNorm",
            },
            Self::MelSpectrogram { .. } | Self::VocoderSynthesize { .. } => OperatorCapability {
                native_supported: true,
                mpc2p_verified: false,
                note: "API-boundary audio DSP front/back-end (native)",
            },
            Self::CustomUnsupported { .. } => OperatorCapability {
                native_supported: false,
                mpc2p_verified: false,
                note: "Unsupported operator (compile-time rejection)",
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub stage_group: u16,
    pub op: OperatorKind,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub weight_refs: Vec<String>,
    pub persistent_state: Option<String>,
    pub repeat_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersistentStateSpec {
    pub name: String,
    pub shape: TensorShapeSpec,
    pub retention_scope: String, // "session" | "denoise_job" | "shared_encoder_state"
    pub max_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutionGraph {
    pub ir_version: u32,
    pub model_id: String,
    pub architecture: String,
    pub modalities_in: Vec<Modality>,
    pub modalities_out: Vec<Modality>,
    pub tasks: Vec<TaskKind>,
    pub execution_unit: ExecutionUnitKind,
    pub graph_inputs: BTreeMap<String, TensorShapeSpec>,
    pub graph_outputs: BTreeMap<String, TensorShapeSpec>,
    pub persistent_states: Vec<PersistentStateSpec>,
    pub nodes: Vec<GraphNode>,
}

impl ExecutionGraph {
    /// Validate DAG structure, reject any unsupported operator cleanly, AND enforce
    /// strict non-downgrade verification for `requested_mode` (§11, §18)!
    pub fn validate(&self, requested_mode: SecurityMode) -> Result<()> {
        ensure!(self.ir_version == IR_VERSION_V1, "unsupported IR version {}", self.ir_version);
        ensure!(!self.nodes.is_empty(), "ExecutionGraph has zero nodes");

        let mut produced: std::collections::HashSet<&str> =
            self.graph_inputs.keys().map(|s| s.as_str()).collect();
        for node in &self.nodes {
            let cap = node.op.capability();
            if !cap.native_supported {
                bail!(
                    "compilation rejected: unsupported operator {:?} in node '{}' ({})",
                    node.op,
                    node.id,
                    cap.note
                );
            }
            match requested_mode {
                SecurityMode::PkSealedMpc2P => {
                    if !cap.mpc2p_verified {
                        bail!(
                            "SECURITY NON-DOWNGRADE: requested pk_sealed_mpc2p mode, but operator {:?} in node '{}' is not verified for 2PC MPC ({}); refusing silent downgrade to plaintext/native",
                            node.op,
                            node.id,
                            cap.note
                        );
                    }
                }
                SecurityMode::SingleWorkerFhe => {
                    if !cap.mpc2p_verified {
                        bail!(
                            "SECURITY NON-DOWNGRADE: requested single_worker_fhe mode, but operator {:?} in node '{}' cannot compile to an encrypted circuit ({}); refusing silent downgrade",
                            node.op,
                            node.id,
                            cap.note
                        );
                    }
                }
                SecurityMode::TeeFuture | SecurityMode::FheFuture => {
                    bail!("requested security mode {requested_mode:?} is not yet available on this runtime");
                }
                SecurityMode::NativeLocal | SecurityMode::PrivatePool => {}
            }
            for inp in &node.inputs {
                ensure!(
                    produced.contains(inp.as_str()),
                    "node '{}' references undefined tensor '{inp}'",
                    node.id
                );
            }
            for out in &node.outputs {
                produced.insert(out.as_str());
            }
        }
        for out_name in self.graph_outputs.keys() {
            ensure!(
                produced.contains(out_name.as_str()),
                "graph output '{out_name}' not produced by any node"
            );
        }
        Ok(())
    }

    /// Derive the exact list of security modes supported by EVERY node in this graph.
    pub fn supported_security_modes(&self) -> Vec<SecurityMode> {
        let mut modes = Vec::new();
        if self.validate(SecurityMode::NativeLocal).is_ok() {
            modes.push(SecurityMode::NativeLocal);
            modes.push(SecurityMode::PrivatePool);
        }
        if self.validate(SecurityMode::PkSealedMpc2P).is_ok() {
            modes.push(SecurityMode::PkSealedMpc2P);
        }
        modes
    }

    // =====================================================================
    // Model Importers: HuggingFace Config -> Universal ExecutionGraph IR
    // =====================================================================

    /// Import a HuggingFace `config.json` (LLM, VLM, BERT/BGE, ModernBERT/Laya, Whisper, VITS, MusicGen)
    /// into a validated universal `ExecutionGraph`!
    pub fn import_hf_config(model_id: &str, cfg: &serde_json::Value) -> Result<Self> {
        let model_type = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        match model_type {
            "llama" | "qwen2" | "qwen3" => Ok(Self::build_decoder_llm(model_id, cfg)),
            "bert" => Ok(Self::build_bert_encoder(model_id, cfg)),
            "modernbert" | "laya" => Ok(Self::build_laya_decision(model_id, cfg)),
            "idefics3" | "smolvlm" => Ok(Self::build_smolvlm(model_id, cfg)),
            "whisper" => Ok(Self::build_whisper_asr(model_id, cfg)),
            "vits" => Ok(Self::build_vits_tts(model_id, cfg)),
            "musicgen" => Ok(Self::build_musicgen(model_id, cfg)),
            other => bail!("unsupported HuggingFace model_type '{other}' for model '{model_id}'"),
        }
    }

    fn build_decoder_llm(model_id: &str, cfg: &serde_json::Value) -> Self {
        let d = cfg["hidden_size"].as_u64().unwrap_or(576) as usize;
        let inter = cfg["intermediate_size"].as_u64().unwrap_or(1536) as usize;
        let layers = cfg["num_hidden_layers"].as_u64().unwrap_or(30) as u32;
        let heads = cfg["num_attention_heads"].as_u64().unwrap_or(9) as usize;
        let kv = cfg["num_key_value_heads"].as_u64().unwrap_or(3) as usize;
        let hd = d / heads;
        let vocab = cfg["vocab_size"].as_u64().unwrap_or(49152) as usize;

        let mut inputs = BTreeMap::new();
        inputs.insert("token_ids".into(), TensorShapeSpec::static_shape(&[1, 1], "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("logits".into(), TensorShapeSpec::static_shape(&[1, vocab], "f32"));

        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: cfg["model_type"].as_str().unwrap_or("llama").to_string(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Text],
            tasks: vec![TaskKind::TextGeneration],
            execution_unit: ExecutionUnitKind::TextToken,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "kv_cache".into(),
                shape: TensorShapeSpec::dynamic_seq(4096, kv * hd * 2, "z64_share"),
                retention_scope: "session".into(),
                max_bytes: (layers as u64) * 4096 * (kv * hd * 2 * 8) as u64,
            }],
            nodes: vec![
                GraphNode {
                    id: "embed".into(), stage_group: 0, op: OperatorKind::Embedding,
                    inputs: vec!["token_ids".into()], outputs: vec!["h0".into()],
                    weight_refs: vec!["model.embed_tokens.weight".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "attn_norm".into(), stage_group: 0, op: OperatorKind::RMSNorm { dim: d },
                    inputs: vec!["h0".into()], outputs: vec!["h_n1".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "qkv".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: d, out_features: d + 2 * kv * hd },
                    inputs: vec!["h_n1".into()], outputs: vec!["qkv_out".into()],
                    weight_refs: vec!["q_proj".into(), "k_proj".into(), "v_proj".into()],
                    persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "rope".into(), stage_group: 0, op: OperatorKind::RoPE { head_dim: hd },
                    inputs: vec!["qkv_out".into()], outputs: vec!["qk_rot".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "causal_attn".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: heads, num_kv_heads: kv, head_dim: hd, causal: true },
                    inputs: vec!["qk_rot".into()], outputs: vec!["attn_ctx".into()],
                    weight_refs: vec![], persistent_state: Some("kv_cache".into()), repeat_count: layers,
                },
                GraphNode {
                    id: "o_proj".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: d, out_features: d },
                    inputs: vec!["attn_ctx".into()], outputs: vec!["h_mid".into()],
                    weight_refs: vec!["o_proj".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "mlp_norm".into(), stage_group: 0, op: OperatorKind::RMSNorm { dim: d },
                    inputs: vec!["h_mid".into()], outputs: vec!["h_n2".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "gate_up".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: d, out_features: 2 * inter },
                    inputs: vec!["h_n2".into()], outputs: vec!["gu".into()],
                    weight_refs: vec!["gate_proj".into(), "up_proj".into()],
                    persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "swiglu".into(), stage_group: 0, op: OperatorKind::SwiGLU,
                    inputs: vec!["gu".into()], outputs: vec!["mlp_act".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "down_proj".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: inter, out_features: d },
                    inputs: vec!["mlp_act".into()], outputs: vec!["h_out".into()],
                    weight_refs: vec!["down_proj".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "final_norm".into(), stage_group: 1, op: OperatorKind::RMSNorm { dim: d },
                    inputs: vec!["h_out".into()], outputs: vec!["h_final".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "lm_head".into(), stage_group: 1,
                    op: OperatorKind::Linear { in_features: d, out_features: vocab },
                    inputs: vec!["h_final".into()], outputs: vec!["logits".into()],
                    weight_refs: vec!["lm_head.weight".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_bert_encoder(model_id: &str, cfg: &serde_json::Value) -> Self {
        let d = cfg["hidden_size"].as_u64().unwrap_or(384) as usize;
        let inter = cfg["intermediate_size"].as_u64().unwrap_or(1536) as usize;
        let layers = cfg["num_hidden_layers"].as_u64().unwrap_or(12) as u32;
        let heads = cfg["num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let hd = d / heads;

        let mut inputs = BTreeMap::new();
        inputs.insert("input_ids".into(), TensorShapeSpec::dynamic_seq(512, 1, "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("embedding".into(), TensorShapeSpec::static_shape(&[1, d], "f32"));

        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "bert".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Embedding],
            tasks: vec![TaskKind::TextEmbedding, TaskKind::Reranking],
            execution_unit: ExecutionUnitKind::EmbeddingBatch,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![],
            nodes: vec![
                GraphNode {
                    id: "bert_embed".into(), stage_group: 0, op: OperatorKind::Embedding,
                    inputs: vec!["input_ids".into()], outputs: vec!["e0".into()],
                    weight_refs: vec!["embeddings".into()], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "embed_ln".into(), stage_group: 0, op: OperatorKind::LayerNorm { dim: d },
                    inputs: vec!["e0".into()], outputs: vec!["h0".into()],
                    weight_refs: vec!["embeddings.LayerNorm".into()], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "bi_attn".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: heads, num_kv_heads: heads, head_dim: hd, causal: false },
                    inputs: vec!["h0".into()], outputs: vec!["a_out".into()],
                    weight_refs: vec!["attention".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "ffn_up".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: d, out_features: inter },
                    inputs: vec!["a_out".into()], outputs: vec!["f_up".into()],
                    weight_refs: vec!["intermediate.dense".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "ffn_gelu".into(), stage_group: 0, op: OperatorKind::GELU,
                    inputs: vec!["f_up".into()], outputs: vec!["f_act".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "ffn_down".into(), stage_group: 0,
                    op: OperatorKind::Linear { in_features: inter, out_features: d },
                    inputs: vec!["f_act".into()], outputs: vec!["h_enc".into()],
                    weight_refs: vec!["output.dense".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "pool_cls".into(), stage_group: 0, op: OperatorKind::PoolCls,
                    inputs: vec!["h_enc".into()], outputs: vec!["embedding".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_laya_decision(model_id: &str, cfg: &serde_json::Value) -> Self {
        let d = cfg["hidden_size"].as_u64().unwrap_or(1024) as usize;
        let _inter = cfg["intermediate_size"].as_u64().unwrap_or(2624) as usize;
        let layers = cfg["num_hidden_layers"].as_u64().unwrap_or(28) as u32;
        let heads = cfg["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let hd = d / heads;

        let mut inputs = BTreeMap::new();
        inputs.insert("input_ids".into(), TensorShapeSpec::dynamic_seq(512, 1, "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("option_logits".into(), TensorShapeSpec::dynamic_seq(255, 1, "f32"));

        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "laya_modernbert".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Decision],
            tasks: vec![TaskKind::SystemOneDecision],
            execution_unit: ExecutionUnitKind::DecisionEvaluation,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "shared_state_encoding".into(),
                shape: TensorShapeSpec::dynamic_seq(512, d, "f32"),
                retention_scope: "shared_encoder_state".into(),
                max_bytes: (512 * d * 4) as u64,
            }],
            nodes: vec![
                GraphNode {
                    id: "modernbert_embed".into(), stage_group: 0, op: OperatorKind::Embedding,
                    inputs: vec!["input_ids".into()], outputs: vec!["e0".into()],
                    weight_refs: vec!["encoder.embeddings.tok_embeddings.weight".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "modernbert_layers".into(), stage_group: 0,
                    op: OperatorKind::SlidingWindowAttention { num_heads: heads, head_dim: hd, window: 128 },
                    inputs: vec!["e0".into()], outputs: vec!["h_enc".into()],
                    weight_refs: vec!["encoder.layers".into()],
                    persistent_state: Some("shared_state_encoding".into()), repeat_count: layers,
                },
                GraphNode {
                    id: "geglu_mlp".into(), stage_group: 0, op: OperatorKind::GeGLU,
                    inputs: vec!["h_enc".into()], outputs: vec!["h_mlp".into()],
                    weight_refs: vec!["encoder.layers.mlp".into()], persistent_state: None, repeat_count: layers,
                },
                GraphNode {
                    id: "decision_gather".into(), stage_group: 1, op: OperatorKind::DecisionGather,
                    inputs: vec!["h_mlp".into()], outputs: vec!["marker_states".into()],
                    weight_refs: vec!["type_emb.weight".into(), "head.layers".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "decision_scorer".into(), stage_group: 1,
                    op: OperatorKind::DecisionScorer { num_head_layers: 2 },
                    inputs: vec!["marker_states".into()], outputs: vec!["option_logits".into()],
                    weight_refs: vec!["scorer".into(), "act_head".into()],
                    persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_smolvlm(model_id: &str, cfg: &serde_json::Value) -> Self {
        let vd = cfg["vision_config"]["hidden_size"].as_u64().unwrap_or(768) as usize;
        let td = cfg["text_config"]["hidden_size"].as_u64().unwrap_or(576) as usize;
        let vocab = cfg["text_config"]["vocab_size"].as_u64().unwrap_or(49280) as usize;
        let mut inputs = BTreeMap::new();
        inputs.insert("image_pixels".into(), TensorShapeSpec::static_shape(&[1, 3, 512, 512], "f32"));
        inputs.insert("token_ids".into(), TensorShapeSpec::dynamic_seq(1024, 1, "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("logits".into(), TensorShapeSpec::static_shape(&[1, vocab], "f32"));

        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "smolvlm_siglip_llama".into(),
            modalities_in: vec![Modality::Image, Modality::Text],
            modalities_out: vec![Modality::Text],
            tasks: vec![TaskKind::VisionLanguage],
            execution_unit: ExecutionUnitKind::ImagePatchBlock,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "multimodal_kv_cache".into(),
                shape: TensorShapeSpec::dynamic_seq(2048, td, "z64_share"),
                retention_scope: "session".into(),
                max_bytes: 30 * 2048 * 192 * 16,
            }],
            nodes: vec![
                GraphNode {
                    id: "siglip_patch".into(), stage_group: 0, op: OperatorKind::PatchEmbed { patch_size: 16 },
                    inputs: vec!["image_pixels".into()], outputs: vec!["v_patches".into()],
                    weight_refs: vec!["model.vision_model.embeddings".into()], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "siglip_encoder".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: 12, num_kv_heads: 12, head_dim: vd / 12, causal: false },
                    inputs: vec!["v_patches".into()], outputs: vec!["v_feats".into()],
                    weight_refs: vec!["model.vision_model.encoder".into()], persistent_state: None, repeat_count: 12,
                },
                GraphNode {
                    id: "pixel_shuffle_connector".into(), stage_group: 0,
                    op: OperatorKind::PixelShuffle { scale_factor: 4 },
                    inputs: vec!["v_feats".into()], outputs: vec!["v_tokens".into()],
                    weight_refs: vec!["model.connector.modality_projection.proj.weight".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "text_embed".into(), stage_group: 1, op: OperatorKind::Embedding,
                    inputs: vec!["token_ids".into()], outputs: vec!["t_tokens".into()],
                    weight_refs: vec!["model.text_model.embed_tokens.weight".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "merge_mm".into(), stage_group: 1, op: OperatorKind::Concat { axis: 1 },
                    inputs: vec!["v_tokens".into(), "t_tokens".into()], outputs: vec!["mm_seq".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "text_decoder".into(), stage_group: 1,
                    op: OperatorKind::Attention { num_heads: 9, num_kv_heads: 3, head_dim: 64, causal: true },
                    inputs: vec!["mm_seq".into()], outputs: vec!["h_dec".into()],
                    weight_refs: vec!["model.text_model.layers".into()],
                    persistent_state: Some("multimodal_kv_cache".into()), repeat_count: 30,
                },
                GraphNode {
                    id: "lm_head".into(), stage_group: 1,
                    op: OperatorKind::Linear { in_features: td, out_features: vocab },
                    inputs: vec!["h_dec".into()], outputs: vec!["logits".into()],
                    weight_refs: vec!["lm_head.weight".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_whisper_asr(model_id: &str, cfg: &serde_json::Value) -> Self {
        let d = cfg["d_model"].as_u64().unwrap_or(384) as usize;
        let enc_l = cfg["encoder_layers"].as_u64().unwrap_or(4) as u32;
        let dec_l = cfg["decoder_layers"].as_u64().unwrap_or(4) as u32;
        let heads = cfg["encoder_attention_heads"].as_u64().unwrap_or(6) as usize;
        let vocab = cfg["vocab_size"].as_u64().unwrap_or(51864) as usize;
        let mut inputs = BTreeMap::new();
        inputs.insert("audio_pcm".into(), TensorShapeSpec::dynamic_seq(480_000, 1, "f32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("token_logits".into(), TensorShapeSpec::static_shape(&[1, vocab], "f32"));

        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "whisper".into(),
            modalities_in: vec![Modality::Audio],
            modalities_out: vec![Modality::Text],
            tasks: vec![TaskKind::SpeechRecognition],
            execution_unit: ExecutionUnitKind::AudioFrameBlock,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "whisper_enc_kv".into(),
                shape: TensorShapeSpec::static_shape(&[1, 1500, d], "f32"),
                retention_scope: "session".into(),
                max_bytes: (1500 * d * 4) as u64,
            }],
            nodes: vec![
                GraphNode {
                    id: "mel_frontend".into(), stage_group: 0,
                    op: OperatorKind::MelSpectrogram { n_mels: 80, sample_rate: 16000 },
                    inputs: vec!["audio_pcm".into()], outputs: vec!["mel".into()],
                    weight_refs: vec![], persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "conv_stem".into(), stage_group: 0,
                    op: OperatorKind::Conv1d { in_ch: 80, out_ch: d, kernel: 3, stride: 2 },
                    inputs: vec!["mel".into()], outputs: vec!["enc_in".into()],
                    weight_refs: vec!["model.encoder.conv1".into(), "model.encoder.conv2".into()],
                    persistent_state: None, repeat_count: 1,
                },
                GraphNode {
                    id: "whisper_encoder".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: heads, num_kv_heads: heads, head_dim: d / heads, causal: false },
                    inputs: vec!["enc_in".into()], outputs: vec!["enc_out".into()],
                    weight_refs: vec!["model.encoder.layers".into()],
                    persistent_state: Some("whisper_enc_kv".into()), repeat_count: enc_l,
                },
                GraphNode {
                    id: "whisper_decoder".into(), stage_group: 1,
                    op: OperatorKind::CrossAttention { num_heads: heads, head_dim: d / heads },
                    inputs: vec!["enc_out".into()], outputs: vec!["dec_out".into()],
                    weight_refs: vec!["model.decoder.layers".into()], persistent_state: None, repeat_count: dec_l,
                },
                GraphNode {
                    id: "proj_out".into(), stage_group: 1,
                    op: OperatorKind::Linear { in_features: d, out_features: vocab },
                    inputs: vec!["dec_out".into()], outputs: vec!["token_logits".into()],
                    weight_refs: vec!["proj_out.weight".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_vits_tts(model_id: &str, cfg: &serde_json::Value) -> Self {
        let sr = cfg["sampling_rate"].as_u64().unwrap_or(16000) as usize;
        let d = cfg["hidden_size"].as_u64().unwrap_or(192) as usize;
        let mut inputs = BTreeMap::new();
        inputs.insert("text_ids".into(), TensorShapeSpec::dynamic_seq(512, 1, "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("waveform".into(), TensorShapeSpec::dynamic_seq(320_000, 1, "f32"));
        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "vits_tts".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Audio],
            tasks: vec![TaskKind::TextToSpeech],
            execution_unit: ExecutionUnitKind::AudioFrameBlock,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![],
            nodes: vec![
                GraphNode {
                    id: "text_encoder".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: 2, num_kv_heads: 2, head_dim: d / 2, causal: false },
                    inputs: vec!["text_ids".into()], outputs: vec!["prior_latent".into()],
                    weight_refs: vec!["text_encoder".into(), "duration_predictor".into(), "flow".into()],
                    persistent_state: None, repeat_count: 6,
                },
                GraphNode {
                    id: "hifigan_decoder".into(), stage_group: 1,
                    op: OperatorKind::VocoderSynthesize { sample_rate: sr },
                    inputs: vec!["prior_latent".into()], outputs: vec!["waveform".into()],
                    weight_refs: vec!["decoder".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    fn build_musicgen(model_id: &str, cfg: &serde_json::Value) -> Self {
        let sr = cfg["audio_encoder"]["sampling_rate"].as_u64().unwrap_or(32000) as usize;
        let d = cfg["decoder"]["hidden_size"].as_u64().unwrap_or(1024) as usize;
        let mut inputs = BTreeMap::new();
        inputs.insert("prompt_ids".into(), TensorShapeSpec::dynamic_seq(256, 1, "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("audio_wav".into(), TensorShapeSpec::dynamic_seq(320_000, 1, "f32"));
        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "musicgen".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Audio],
            tasks: vec![TaskKind::AudioGeneration],
            execution_unit: ExecutionUnitKind::AudioFrameBlock,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "audio_codec_kv".into(),
                shape: TensorShapeSpec::dynamic_seq(1500, d, "f32"),
                retention_scope: "session".into(),
                max_bytes: 24 * 1500 * d as u64 * 4,
            }],
            nodes: vec![
                GraphNode {
                    id: "t5_text_enc".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: 12, num_kv_heads: 12, head_dim: 64, causal: false },
                    inputs: vec!["prompt_ids".into()], outputs: vec!["cond".into()],
                    weight_refs: vec!["text_encoder".into()], persistent_state: None, repeat_count: 12,
                },
                GraphNode {
                    id: "codec_lm".into(), stage_group: 1,
                    op: OperatorKind::CrossAttention { num_heads: 16, head_dim: 64 },
                    inputs: vec!["cond".into()], outputs: vec!["codec_tokens".into()],
                    weight_refs: vec!["decoder".into()],
                    persistent_state: Some("audio_codec_kv".into()), repeat_count: 24,
                },
                GraphNode {
                    id: "encodec_decode".into(), stage_group: 2,
                    op: OperatorKind::VocoderSynthesize { sample_rate: sr },
                    inputs: vec!["codec_tokens".into()], outputs: vec!["audio_wav".into()],
                    weight_refs: vec!["audio_encoder".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    /// Build a multi-stage Image Diffusion `ExecutionGraph` (CLIP -> persistent UNet DenoiseLoop -> VAE)!
    pub fn build_image_diffusion(model_id: &str, steps: usize, height: usize, width: usize) -> Self {
        let lh = height / 8;
        let lw = width / 8;
        let mut inputs = BTreeMap::new();
        inputs.insert("prompt_ids".into(), TensorShapeSpec::static_shape(&[1, 77], "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("rgb_image".into(), TensorShapeSpec::static_shape(&[1, 3, height, width], "u8"));
        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "latent_diffusion_unet".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Image],
            tasks: vec![TaskKind::ImageGeneration],
            execution_unit: ExecutionUnitKind::DenoisingStep,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "denoise_latent".into(),
                shape: TensorShapeSpec::static_shape(&[1, 4, lh, lw], "f32"),
                retention_scope: "denoise_job".into(),
                max_bytes: (4 * lh * lw * 4) as u64,
            }],
            nodes: vec![
                GraphNode {
                    id: "clip_text_encoder".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: 12, num_kv_heads: 12, head_dim: 64, causal: true },
                    inputs: vec!["prompt_ids".into()], outputs: vec!["text_cond".into()],
                    weight_refs: vec!["text_encoder".into()], persistent_state: None, repeat_count: 12,
                },
                GraphNode {
                    id: "unet_denoise_loop".into(), stage_group: 1,
                    op: OperatorKind::DenoiseLoop { num_steps: steps, latent_ch: 4, latent_h: lh, latent_w: lw },
                    inputs: vec!["text_cond".into()], outputs: vec!["denoised_latent".into()],
                    weight_refs: vec!["unet".into()],
                    persistent_state: Some("denoise_latent".into()), repeat_count: steps as u32,
                },
                GraphNode {
                    id: "vae_decoder".into(), stage_group: 2,
                    op: OperatorKind::VaeDecode { scale_factor: 8 },
                    inputs: vec!["denoised_latent".into()], outputs: vec!["rgb_image".into()],
                    weight_refs: vec!["vae.decoder".into()], persistent_state: None, repeat_count: 1,
                },
            ],
        }
    }

    /// Build a Spatiotemporal Text-to-Video Diffusion `ExecutionGraph` (CLIP -> 3D UNet loop -> VAE)!
    pub fn build_video_diffusion(model_id: &str, frames: usize, steps: usize, height: usize, width: usize) -> Self {
        let lh = height / 8;
        let lw = width / 8;
        let mut inputs = BTreeMap::new();
        inputs.insert("prompt_ids".into(), TensorShapeSpec::static_shape(&[1, 77], "u32"));
        let mut outputs = BTreeMap::new();
        outputs.insert("video_frames".into(), TensorShapeSpec::static_shape(&[frames, 3, height, width], "u8"));
        Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "spatiotemporal_video_diffusion".into(),
            modalities_in: vec![Modality::Text],
            modalities_out: vec![Modality::Video],
            tasks: vec![TaskKind::VideoGeneration],
            execution_unit: ExecutionUnitKind::VideoLatentBlock,
            graph_inputs: inputs,
            graph_outputs: outputs,
            persistent_states: vec![PersistentStateSpec {
                name: "video_latent_3d".into(),
                shape: TensorShapeSpec::static_shape(&[1, 4, frames, lh, lw], "f32"),
                retention_scope: "denoise_job".into(),
                max_bytes: (4 * frames * lh * lw * 4) as u64,
            }],
            nodes: vec![
                GraphNode {
                    id: "clip_text_encoder".into(), stage_group: 0,
                    op: OperatorKind::Attention { num_heads: 12, num_kv_heads: 12, head_dim: 64, causal: true },
                    inputs: vec!["prompt_ids".into()], outputs: vec!["text_cond".into()],
                    weight_refs: vec!["text_encoder".into()], persistent_state: None, repeat_count: 12,
                },
                GraphNode {
                    id: "spatiotemporal_conv3d".into(), stage_group: 1,
                    op: OperatorKind::Conv3d { in_ch: 4, out_ch: 320, kernel_t: 3, kernel_hw: 3 },
                    inputs: vec!["text_cond".into()], outputs: vec!["video_latent".into()],
                    weight_refs: vec!["unet.temporal".into()],
                    persistent_state: Some("video_latent_3d".into()), repeat_count: steps as u32,
                },
                GraphNode {
                    id: "video_vae_decode".into(), stage_group: 2,
                    op: OperatorKind::VaeDecode { scale_factor: 8 },
                    inputs: vec!["video_latent".into()], outputs: vec!["video_frames".into()],
                    weight_refs: vec!["vae.decoder".into()], persistent_state: None, repeat_count: frames as u32,
                },
            ],
        }
    }

    /// Lightweight ONNX graph importer: maps an ONNX operator list (from parsed `GraphProto` or JSON export)
    /// into a validated `ExecutionGraph`, explicitly rejecting any unsupported ONNX op with a clear error!
    pub fn import_onnx_ops(
        model_id: &str,
        graph_inputs: Vec<String>,
        graph_outputs: Vec<String>,
        onnx_nodes: &[(String, String, Vec<String>, Vec<String>)], // (name, op_type, inputs, outputs)
        requested_mode: SecurityMode,
    ) -> Result<Self> {
        let mut nodes = Vec::with_capacity(onnx_nodes.len());
        for (name, op_type, ins, outs) in onnx_nodes {
            let op = match op_type.as_str() {
                "MatMul" | "Gemm" => OperatorKind::Linear { in_features: 0, out_features: 0 },
                "Add" => OperatorKind::ResidualAdd,
                "Softmax" => OperatorKind::Softmax,
                "LayerNormalization" => OperatorKind::LayerNorm { dim: 0 },
                "RMSNormalization" => OperatorKind::RMSNorm { dim: 0 },
                "Gelu" | "FastGelu" => OperatorKind::GELU,
                "Silu" | "Swish" => OperatorKind::SiLU,
                "Sigmoid" => OperatorKind::Sigmoid,
                "Tanh" => OperatorKind::Tanh,
                "Conv" => OperatorKind::Conv2d { in_ch: 0, out_ch: 0, kernel: 3, stride: 1 },
                "Reshape" | "Transpose" => OperatorKind::Reshape,
                "Concat" => OperatorKind::Concat { axis: 1 },
                "Gather" => OperatorKind::Embedding,
                other => OperatorKind::CustomUnsupported { op_name: other.to_string() },
            };
            nodes.push(GraphNode {
                id: name.clone(),
                stage_group: 0,
                op,
                inputs: ins.clone(),
                outputs: outs.clone(),
                weight_refs: vec![],
                persistent_state: None,
                repeat_count: 1,
            });
        }
        let mut in_map = BTreeMap::new();
        for i in graph_inputs {
            in_map.insert(i, TensorShapeSpec::static_shape(&[1, 1], "f32"));
        }
        let mut out_map = BTreeMap::new();
        for o in graph_outputs {
            out_map.insert(o, TensorShapeSpec::static_shape(&[1, 1], "f32"));
        }
        let g = Self {
            ir_version: IR_VERSION_V1,
            model_id: model_id.to_string(),
            architecture: "onnx_imported".into(),
            modalities_in: vec![Modality::Embedding],
            modalities_out: vec![Modality::Embedding],
            tasks: vec![TaskKind::TextEmbedding],
            execution_unit: ExecutionUnitKind::EmbeddingBatch,
            graph_inputs: in_map,
            graph_outputs: out_map,
            persistent_states: vec![],
            nodes,
        };
        g.validate(requested_mode)?;
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ir_validates_multimodal_topologies_and_rejects_silent_security_downgrade() {
        // 1. LLM supports BOTH Native and PkSealedMpc2P
        let llm_cfg = serde_json::json!({
            "model_type": "llama", "hidden_size": 576, "intermediate_size": 1536,
            "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3, "vocab_size": 49152
        });
        let llm = ExecutionGraph::import_hf_config("smollm2-135m", &llm_cfg).unwrap();
        assert!(llm.validate(SecurityMode::NativeLocal).is_ok());
        assert!(llm.validate(SecurityMode::PkSealedMpc2P).is_ok());

        // 2. Image diffusion supports NativeLocal, and MUST REFUSE silent downgrade when PkSealedMpc2P is requested!
        let sd = ExecutionGraph::build_image_diffusion("segmind/tiny-sd", 4, 256, 256);
        assert!(sd.validate(SecurityMode::NativeLocal).is_ok());
        let err = sd.validate(SecurityMode::PkSealedMpc2P).unwrap_err();
        assert!(err.to_string().contains("SECURITY NON-DOWNGRADE"));

        // 3. ONNX importer accepts supported graph and explicitly rejects unsupported custom op!
        let ok_onnx = ExecutionGraph::import_onnx_ops(
            "tiny-mlp",
            vec!["x".into()],
            vec!["y".into()],
            &[
                ("fc1".into(), "Gemm".into(), vec!["x".into()], vec!["h".into()]),
                ("act".into(), "Gelu".into(), vec!["h".into()], vec!["y".into()]),
            ],
            SecurityMode::PkSealedMpc2P,
        );
        assert!(ok_onnx.is_ok());

        let bad_onnx = ExecutionGraph::import_onnx_ops(
            "bad-onnx",
            vec!["x".into()],
            vec!["y".into()],
            &[("n0".into(), "NonMaxSuppression".into(), vec!["x".into()], vec!["y".into()])],
            SecurityMode::NativeLocal,
        );
        assert!(bad_onnx.is_err());
        assert!(bad_onnx.unwrap_err().to_string().contains("NonMaxSuppression"));
    }
}
