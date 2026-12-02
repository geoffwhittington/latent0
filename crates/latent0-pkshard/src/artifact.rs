//! Reusable Signed Compiled Model Shards (`L0PKSH02`).
//!
//! Strictly separates **immutable, publicly distributable, Ed25519-signed compiled model shards**
//! from **session-specific cryptographic binding** (worker identity keys, API HPKE public keys,
//! signed `ExecutionPath` permits, and one-time preprocessing material).
//!
//! A compiled shard NEVER embeds private keys, session public keys, secret masks, or secret shares.
//! Content-addressed by `artifact_id = "sha256:<hex>"` with resumable caching and Ed25519 signature
//! verification before loading into RAM.

use crate::hpke::{from_hex_32, to_hex};
use crate::quant::{ACT_FRAC_BITS, QuantFormat, QuantMatrix, f64_to_z64, host_target_abi};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use latent0::model::{Config, fetch_model_files, load_config, load_layer, mmap_weights};
use latent0_proto::execution_path::ShardArtifactRef;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC_PKSH_V2: &[u8; 8] = b"L0PKSH02";
pub const PKSH_FORMAT_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelArch {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub model_type: String,
    pub qkv_bias: bool,
}

impl ModelArch {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim(),
            vocab_size: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            tie_word_embeddings: cfg.tie_word_embeddings,
            model_type: cfg.model_type.clone(),
            qkv_bias: cfg.qkv_bias(),
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorContract {
    pub dim: usize,
    pub repr: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheLayout {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub bytes_per_token_per_lane: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreprocessReq {
    pub beaver_muls_per_token: usize,
    pub truncations_per_token: usize,
    pub dcf_compares_per_token: usize,
}

/// Canonical JSON header embedded in every `L0PKSH02` artifact and signed by the publisher's Ed25519 key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardHeader {
    pub format_version: u32,
    pub artifact_id: String,
    pub model_id: String,
    pub model_arch: ModelArch,
    pub shard_index: u32,
    pub total_shards: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub has_embedding: bool,
    pub has_final_norm: bool,
    pub has_lm_head: bool,
    pub target_abi: String,
    pub quant_format: QuantFormat,
    pub mpc_protocol: String,
    pub fixed_point_frac_bits: u32,
    pub input_contract: TensorContract,
    pub output_contract: TensorContract,
    pub kv_cache_layout: KvCacheLayout,
    pub preprocessing_req: PreprocessReq,
    pub supported_modes: Vec<String>,
    pub payload_sha256_hex: String,
    pub publisher_ed25519_pk_hex: String,
}

impl ShardHeader {
    pub fn to_artifact_ref(&self, size_bytes: u64, resident_in_ram: bool) -> ShardArtifactRef {
        ShardArtifactRef {
            artifact_id: self.artifact_id.clone(),
            model_id: self.model_id.clone(),
            shard_index: self.shard_index,
            total_shards: self.total_shards,
            layer_start: self.layer_start,
            layer_end: self.layer_end,
            target_abi: self.target_abi.clone(),
            quant_format: self.quant_format.as_str().to_string(),
            size_bytes,
            resident_in_ram,
        }
    }
}

/// Compiled layer weights for exact 2PC `Z_{2^64}` execution.
/// Input RMSNorm `gamma` is folded into `q_proj/k_proj/v_proj` at compile time, and
/// post-attention RMSNorm `gamma` is folded into `gate_proj/up_proj` at compile time!
#[derive(Clone, Debug)]
pub struct CompiledLayer {
    pub layer_idx: usize,
    /// `[q_dim, hidden]` with `input_layernorm.weight` folded into columns.
    pub q_proj: QuantMatrix,
    /// `[kv_dim, hidden]` with `input_layernorm.weight` folded into columns.
    pub k_proj: QuantMatrix,
    /// `[kv_dim, hidden]` with `input_layernorm.weight` folded into columns.
    pub v_proj: QuantMatrix,
    /// Optional fixed-point (`2^16`) Q/K/V biases (Qwen2.5).
    pub q_bias_z64: Option<Vec<u64>>,
    pub k_bias_z64: Option<Vec<u64>>,
    pub v_bias_z64: Option<Vec<u64>>,
    /// `[hidden, q_dim]`
    pub o_proj: QuantMatrix,
    /// `[inter, hidden]` with `post_attention_layernorm.weight` folded into columns.
    pub gate_proj: QuantMatrix,
    /// `[inter, hidden]` with `post_attention_layernorm.weight` folded into columns.
    pub up_proj: QuantMatrix,
    /// `[hidden, inter]`
    pub down_proj: QuantMatrix,
}

impl CompiledLayer {
    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.layer_idx as u32).to_le_bytes());
        self.q_proj.write_to(buf);
        self.k_proj.write_to(buf);
        self.v_proj.write_to(buf);
        write_opt_u64_vec(buf, &self.q_bias_z64);
        write_opt_u64_vec(buf, &self.k_bias_z64);
        write_opt_u64_vec(buf, &self.v_bias_z64);
        self.o_proj.write_to(buf);
        self.gate_proj.write_to(buf);
        self.up_proj.write_to(buf);
        self.down_proj.write_to(buf);
    }

    pub fn read_from(data: &[u8], off: &mut usize) -> Result<Self> {
        ensure!(*off + 4 <= data.len(), "layer header truncated");
        let layer_idx = u32::from_le_bytes(data[*off..*off + 4].try_into()?) as usize;
        *off += 4;
        let q_proj = QuantMatrix::read_from(data, off)?;
        let k_proj = QuantMatrix::read_from(data, off)?;
        let v_proj = QuantMatrix::read_from(data, off)?;
        let q_bias_z64 = read_opt_u64_vec(data, off)?;
        let k_bias_z64 = read_opt_u64_vec(data, off)?;
        let v_bias_z64 = read_opt_u64_vec(data, off)?;
        let o_proj = QuantMatrix::read_from(data, off)?;
        let gate_proj = QuantMatrix::read_from(data, off)?;
        let up_proj = QuantMatrix::read_from(data, off)?;
        let down_proj = QuantMatrix::read_from(data, off)?;
        Ok(Self {
            layer_idx,
            q_proj,
            k_proj,
            v_proj,
            q_bias_z64,
            k_bias_z64,
            v_bias_z64,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.q_proj.byte_size()
            + self.k_proj.byte_size()
            + self.v_proj.byte_size()
            + self.o_proj.byte_size()
            + self.gate_proj.byte_size()
            + self.up_proj.byte_size()
            + self.down_proj.byte_size()
    }
}

/// Complete verified, in-memory resident compiled model shard (`L0PKSH02`).
#[derive(Clone, Debug)]
pub struct CompiledShard {
    pub header: ShardHeader,
    pub signature: [u8; 64],
    /// Optional `[vocab, hidden]` quantized embedding table (stored on shard 0 for worker-side 2PC DPF lookup).
    /// Stored as `[vocab, hidden]` rows: row `v` is token `v`'s embedding!
    pub embedding: Option<QuantMatrix>,
    pub layers: Vec<CompiledLayer>,
    /// Optional `[vocab, hidden]` LM head with `final_norm` folded into columns (stored on terminal shard).
    pub lm_head: Option<QuantMatrix>,
}

impl CompiledShard {
    /// Serialize the binary tensor payload (everything covered by `payload_sha256_hex`).
    pub fn serialize_payload(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        match &self.embedding {
            Some(e) => {
                buf.push(1u8);
                e.write_to(&mut buf);
            }
            None => buf.push(0u8),
        }
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            l.write_to(&mut buf);
        }
        match &self.lm_head {
            Some(h) => {
                buf.push(1u8);
                h.write_to(&mut buf);
            }
            None => buf.push(0u8),
        }
        buf
    }

    /// Sign and write this shard to disk in `L0PKSH02` format, returning total file size in bytes.
    pub fn sign_and_write(&mut self, publisher_sk: &SigningKey, path: &Path) -> Result<u64> {
        let payload = self.serialize_payload();
        let payload_digest: [u8; 32] = Sha256::digest(&payload).into();
        self.header.payload_sha256_hex = to_hex(&payload_digest);
        self.header.publisher_ed25519_pk_hex = to_hex(publisher_sk.verifying_key().as_bytes());
        // Compute deterministic content-addressed artifact_id over canonical meta + payload digest
        let mut id_hdr = self.header.clone();
        id_hdr.artifact_id.clear();
        let id_meta = serde_json::to_vec(&id_hdr)?;
        let mut id_h = Sha256::new();
        id_h.update(b"latent0:l0pksh02:artifact:");
        id_h.update(&id_meta);
        id_h.update(&payload_digest);
        let art_hash: [u8; 32] = id_h.finalize().into();
        self.header.artifact_id = format!("sha256:{}", to_hex(&art_hash));

        let hdr_json = serde_json::to_vec(&self.header)?;
        let hdr_digest: [u8; 32] = Sha256::digest(&hdr_json).into();
        let sig: Signature = publisher_sk.sign(&hdr_digest);
        self.signature = sig.to_bytes();

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("l0pksh.tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(MAGIC_PKSH_V2)?;
        f.write_all(&PKSH_FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&(hdr_json.len() as u32).to_le_bytes())?;
        f.write_all(&hdr_json)?;
        f.write_all(&self.signature)?;
        f.write_all(&payload)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(fs::metadata(path)?.len())
    }

    /// Read ONLY the verified header and Ed25519 signature (fast inspection without loading weights).
    pub fn read_header_verified(
        path: &Path,
        trusted_publisher_pk: Option<&[u8; 32]>,
    ) -> Result<(ShardHeader, [u8; 64], usize)> {
        let mut f = File::open(path).with_context(|| format!("opening shard {}", path.display()))?;
        let mut prefix = [0u8; 16];
        f.read_exact(&mut prefix)?;
        ensure!(&prefix[0..8] == MAGIC_PKSH_V2, "invalid L0PKSH02 magic");
        let ver = u32::from_le_bytes(prefix[8..12].try_into()?);
        ensure!(ver == PKSH_FORMAT_VERSION, "unsupported L0PKSH version {ver}");
        let hdr_len = u32::from_le_bytes(prefix[12..16].try_into()?) as usize;
        ensure!(hdr_len <= 4 * 1024 * 1024, "shard header unreasonably large");

        let mut hdr_json = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_json)?;
        let mut sig_bytes = [0u8; 64];
        f.read_exact(&mut sig_bytes)?;

        let header: ShardHeader = serde_json::from_slice(&hdr_json)?;
        let pk_bytes = from_hex_32(&header.publisher_ed25519_pk_hex)?;
        if let Some(expected_pk) = trusted_publisher_pk {
            ensure!(
                &pk_bytes == expected_pk,
                "shard publisher key mismatch (untrusted publisher rejected)"
            );
        }
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| anyhow::anyhow!("invalid publisher ed25519 pk: {e}"))?;
        let sig = Signature::from_bytes(&sig_bytes);
        let hdr_digest: [u8; 32] = Sha256::digest(&hdr_json).into();
        vk.verify(&hdr_digest, &sig)
            .map_err(|_| anyhow::anyhow!("invalid L0PKSH02 Ed25519 signature"))?;

        Ok((header, sig_bytes, 16 + hdr_len + 64))
    }

    /// Load and cryptographically verify an entire `L0PKSH02` shard (Ed25519 signature +
    /// SHA-256 payload digest + content-addressed `artifact_id` check).
    pub fn load_verified(path: &Path, trusted_publisher_pk: Option<&[u8; 32]>) -> Result<Self> {
        let (header, signature, payload_offset) =
            Self::read_header_verified(path, trusted_publisher_pk)?;
        let file = File::open(path)?;
        // SAFETY: read-only mmap of immutable content-addressed shard file
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        ensure!(mmap.len() >= payload_offset, "shard file truncated");
        let payload = &mmap[payload_offset..];

        // 1. Verify payload SHA-256
        let actual_payload_digest: [u8; 32] = Sha256::digest(payload).into();
        let expected_payload_digest = from_hex_32(&header.payload_sha256_hex)?;
        ensure!(
            actual_payload_digest == expected_payload_digest,
            "L0PKSH02 payload SHA-256 corruption detected"
        );

        // 2. Verify content-addressed artifact_id matches header + payload
        let mut id_hdr = header.clone();
        id_hdr.artifact_id.clear();
        let id_meta = serde_json::to_vec(&id_hdr)?;
        let mut id_h = Sha256::new();
        id_h.update(b"latent0:l0pksh02:artifact:");
        id_h.update(&id_meta);
        id_h.update(&actual_payload_digest);
        let expected_art_id = format!("sha256:{}", to_hex(&id_h.finalize()));
        ensure!(
            header.artifact_id == expected_art_id,
            "L0PKSH02 artifact_id mismatch: {} != {}",
            header.artifact_id,
            expected_art_id
        );

        // 3. Deserialize tensors
        let mut off = 0usize;
        ensure!(off < payload.len(), "missing embedding flag");
        let has_emb = payload[off];
        off += 1;
        let embedding = if has_emb == 1 {
            Some(QuantMatrix::read_from(payload, &mut off)?)
        } else {
            None
        };
        ensure!(off + 4 <= payload.len(), "missing layer count");
        let num_layers = u32::from_le_bytes(payload[off..off + 4].try_into()?) as usize;
        off += 4;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(CompiledLayer::read_from(payload, &mut off)?);
        }
        ensure!(off < payload.len(), "missing lm_head flag");
        let has_head = payload[off];
        off += 1;
        let lm_head = if has_head == 1 {
            Some(QuantMatrix::read_from(payload, &mut off)?)
        } else {
            None
        };
        ensure!(off == payload.len(), "trailing unparsed bytes in shard payload");

        Ok(Self {
            header,
            signature,
            embedding,
            layers,
            lm_head,
        })
    }
}

/// Content-addressed artifact cache supporting deduplication, resumable chunked downloads,
/// and integrity verification.
#[derive(Clone, Debug)]
pub struct ShardCache {
    pub root: PathBuf,
}

impl ShardCache {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn path_for(&self, artifact_id: &str) -> PathBuf {
        let clean = artifact_id.strip_prefix("sha256:").unwrap_or(artifact_id);
        self.root.join(format!("{clean}.l0pksh02"))
    }

    pub fn contains(&self, artifact_id: &str) -> bool {
        self.path_for(artifact_id).exists()
    }

    /// Resumably copy/download a shard from a source path into the content-addressed cache
    /// (supports resuming interrupted `.part` transfers and deduplicating already-cached artifacts).
    pub fn fetch_resumable_from_path(
        &self,
        source: &Path,
        expected_artifact_id: &str,
        trusted_publisher_pk: Option<&[u8; 32]>,
        chunk_bytes: usize,
    ) -> Result<(PathBuf, bool, u64)> {
        let dst = self.path_for(expected_artifact_id);
        if dst.exists() {
            // Deduplicated cache hit! Verify header before trusting
            let (hdr, _, _) = CompiledShard::read_header_verified(&dst, trusted_publisher_pk)?;
            if hdr.artifact_id == expected_artifact_id {
                return Ok((dst, true, 0));
            }
            let _ = fs::remove_file(&dst);
        }
        let part = dst.with_extension("l0pksh02.part");
        let mut existing_len = part.metadata().map(|m| m.len()).unwrap_or(0);
        let src_len = fs::metadata(source)?.len();
        if existing_len > src_len {
            let _ = fs::remove_file(&part);
            existing_len = 0;
        }
        let mut src_f = File::open(source)?;
        src_f.seek(SeekFrom::Start(existing_len))?;
        let mut dst_f = OpenOptions::new().create(true).append(true).open(&part)?;
        let mut buf = vec![0u8; chunk_bytes.max(64 * 1024)];
        let mut transferred = 0u64;
        loop {
            let n = src_f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            dst_f.write_all(&buf[..n])?;
            transferred += n as u64;
        }
        dst_f.flush()?;
        drop(dst_f);

        // Full signature + SHA-256 + artifact_id verification BEFORE promoting from .part!
        let verified = CompiledShard::load_verified(&part, trusted_publisher_pk)?;
        ensure!(
            verified.header.artifact_id == expected_artifact_id,
            "fetched artifact_id mismatch"
        );
        fs::rename(&part, &dst)?;
        Ok((dst, false, transferred))
    }
}

/// Summary record returned by `compile_model_to_shards`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledModelManifest {
    pub model_id: String,
    pub quant_format: QuantFormat,
    pub target_abi: String,
    pub total_shards: u32,
    pub publisher_ed25519_pk_hex: String,
    pub shards: Vec<CompiledShardEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledShardEntry {
    pub shard_index: u32,
    pub artifact_id: String,
    pub file_path: PathBuf,
    pub size_bytes: u64,
    pub layer_start: u32,
    pub layer_end: u32,
    pub has_embedding: bool,
    pub has_lm_head: bool,
}

/// Compile a real pretrained Hugging Face model into `num_shards` independently verifiable,
/// Ed25519-signed `L0PKSH02` shards. Loads layers streaming from mmap'd safetensors so even
/// 7B models compile smoothly on a 30 GiB machine!
pub fn compile_model_to_shards(
    model_id: &str,
    num_shards: usize,
    quant_format: QuantFormat,
    out_dir: &Path,
    publisher_sk: &SigningKey,
) -> Result<CompiledModelManifest> {
    ensure!(num_shards >= 1, "num_shards must be >= 1");
    fs::create_dir_all(out_dir)?;

    let files = fetch_model_files(model_id)
        .with_context(|| format!("locating HF cache files for {model_id}"))?;
    let cfg = load_config(&files)?;
    let arch = ModelArch::from_config(&cfg);
    let total_layers = cfg.num_hidden_layers;
    let num_shards = num_shards.min(total_layers.max(1));
    let st = mmap_weights(&files)?;
    let dev = Device::Cpu;

    // Partition layers evenly across shards
    let mut ranges = Vec::with_capacity(num_shards);
    for s in 0..num_shards {
        let l0 = s * total_layers / num_shards;
        let l1 = (s + 1) * total_layers / num_shards;
        ranges.push((l0, l1));
    }

    let mut entries = Vec::with_capacity(num_shards);
    for (s_idx, &(l0, l1)) in ranges.iter().enumerate() {
        let is_first = s_idx == 0;
        let is_last = s_idx + 1 == num_shards;

        let text_prefix = if cfg.vlm.is_some() {
            "model.text_model."
        } else {
            "model."
        };
        let emb_key = format!("{text_prefix}embed_tokens.weight");
        let norm_key = format!("{text_prefix}norm.weight");

        // 1. Embedding table on shard 0 (for worker-side 2PC DPF private embedding lookup)
        let embedding = if is_first {
            let emb_t = st.load(&emb_key, &dev)?.to_dtype(DType::F32)?;
            let emb_vec = tensor_to_f32_vec(&emb_t)?;
            Some(QuantMatrix::quantize(
                &emb_vec,
                arch.vocab_size,
                arch.hidden_size,
                quant_format,
            ))
        } else {
            None
        };

        // 2. Layers [l0..l1) with RMSNorm gamma folded into QKV and Gate/Up at compile time!
        let mut layers = Vec::with_capacity(l1 - l0);
        for li in l0..l1 {
            let lw = load_layer(&st, &cfg, li, true, false)?;
            let attn_gamma = tensor_to_f32_vec(&lw.attn_norm.to_dtype(DType::F32)?)?;
            let mlp_gamma = tensor_to_f32_vec(&lw.mlp_norm.to_dtype(DType::F32)?)?;

            let q_f32 = tensor_to_f32_vec(&lw.q.to_dtype(DType::F32)?)?;
            let k_f32 = tensor_to_f32_vec(&lw.k.to_dtype(DType::F32)?)?;
            let v_f32 = tensor_to_f32_vec(&lw.v.to_dtype(DType::F32)?)?;
            let o_f32 = tensor_to_f32_vec(&lw.o.to_dtype(DType::F32)?)?;
            let gate_f32 = tensor_to_f32_vec(&lw.gate.to_dtype(DType::F32)?)?;
            let up_f32 = tensor_to_f32_vec(&lw.up.to_dtype(DType::F32)?)?;
            let down_f32 = tensor_to_f32_vec(&lw.down.to_dtype(DType::F32)?)?;

            let q_proj = QuantMatrix::quantize_folded(
                &q_f32,
                &attn_gamma,
                arch.q_dim(),
                arch.hidden_size,
                quant_format,
            );
            let k_proj = QuantMatrix::quantize_folded(
                &k_f32,
                &attn_gamma,
                arch.kv_dim(),
                arch.hidden_size,
                quant_format,
            );
            let v_proj = QuantMatrix::quantize_folded(
                &v_f32,
                &attn_gamma,
                arch.kv_dim(),
                arch.hidden_size,
                quant_format,
            );
            let o_proj = QuantMatrix::quantize(
                &o_f32,
                arch.hidden_size,
                arch.q_dim(),
                quant_format,
            );
            let gate_proj = QuantMatrix::quantize_folded(
                &gate_f32,
                &mlp_gamma,
                arch.intermediate_size,
                arch.hidden_size,
                quant_format,
            );
            let up_proj = QuantMatrix::quantize_folded(
                &up_f32,
                &mlp_gamma,
                arch.intermediate_size,
                arch.hidden_size,
                quant_format,
            );
            let down_proj = QuantMatrix::quantize(
                &down_f32,
                arch.hidden_size,
                arch.intermediate_size,
                quant_format,
            );

            let q_bias_z64 = opt_bias_to_z64(&lw.q_bias)?;
            let k_bias_z64 = opt_bias_to_z64(&lw.k_bias)?;
            let v_bias_z64 = opt_bias_to_z64(&lw.v_bias)?;

            layers.push(CompiledLayer {
                layer_idx: li,
                q_proj,
                k_proj,
                v_proj,
                q_bias_z64,
                k_bias_z64,
                v_bias_z64,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        // 3. Final norm folded into LM head on terminal shard!
        let lm_head = if is_last {
            let final_gamma = tensor_to_f32_vec(
                &st.load(&norm_key, &dev)?.to_dtype(DType::F32)?,
            )?;
            let head_t = if st.get("lm_head.weight").is_ok() {
                st.load("lm_head.weight", &dev)?.to_dtype(DType::F32)?
            } else {
                st.load(&emb_key, &dev)?.to_dtype(DType::F32)?
            };
            let head_f32 = tensor_to_f32_vec(&head_t)?;
            Some(QuantMatrix::quantize_folded(
                &head_f32,
                &final_gamma,
                arch.vocab_size,
                arch.hidden_size,
                quant_format,
            ))
        } else {
            None
        };

        let n_layers_here = l1 - l0;
        let kv_bytes_per_tok = n_layers_here * 2 * arch.kv_dim() * 8;
        let d = arch.hidden_size;
        let inter = arch.intermediate_size;
        let header = ShardHeader {
            format_version: PKSH_FORMAT_VERSION,
            artifact_id: String::new(),
            model_id: model_id.to_string(),
            model_arch: arch.clone(),
            shard_index: s_idx as u32,
            total_shards: num_shards as u32,
            layer_start: l0 as u32,
            layer_end: l1 as u32,
            has_embedding: is_first,
            has_final_norm: is_last,
            has_lm_head: is_last,
            target_abi: host_target_abi().to_string(),
            quant_format,
            mpc_protocol: "pk_sealed_mpc2p_z64_v1".to_string(),
            fixed_point_frac_bits: ACT_FRAC_BITS,
            input_contract: TensorContract {
                dim: if is_first { arch.vocab_size } else { d },
                repr: if is_first {
                    "dpf_or_z64_additive_share".into()
                } else {
                    "z64_additive_share".into()
                },
            },
            output_contract: TensorContract {
                dim: if is_last { arch.vocab_size } else { d },
                repr: if is_last {
                    "z64_logit_share".into()
                } else {
                    "z64_additive_share".into()
                },
            },
            kv_cache_layout: KvCacheLayout {
                num_layers: n_layers_here,
                num_kv_heads: arch.num_key_value_heads,
                head_dim: arch.head_dim,
                bytes_per_token_per_lane: kv_bytes_per_tok,
            },
            preprocessing_req: PreprocessReq {
                beaver_muls_per_token: n_layers_here * (2 * d + 5 * inter + arch.q_dim() * 4),
                truncations_per_token: n_layers_here * (4 * d + 3 * inter + arch.q_dim() + 2 * arch.kv_dim()),
                dcf_compares_per_token: n_layers_here * (64 + 17 * inter + 32 * arch.num_attention_heads),
            },
            supported_modes: vec!["serve".into(), "execute".into(), "speculative".into()],
            payload_sha256_hex: String::new(),
            publisher_ed25519_pk_hex: String::new(),
        };

        let mut shard = CompiledShard {
            header,
            signature: [0u8; 64],
            embedding,
            layers,
            lm_head,
        };
        let safe_model = model_id.replace('/', "__");
        let file_path = out_dir.join(format!("{safe_model}.shard{s_idx}of{num_shards}.l0pksh02"));
        let size_bytes = shard.sign_and_write(publisher_sk, &file_path)?;
        entries.push(CompiledShardEntry {
            shard_index: s_idx as u32,
            artifact_id: shard.header.artifact_id.clone(),
            file_path,
            size_bytes,
            layer_start: l0 as u32,
            layer_end: l1 as u32,
            has_embedding: is_first,
            has_lm_head: is_last,
        });
    }

    let manifest = CompiledModelManifest {
        model_id: model_id.to_string(),
        quant_format,
        target_abi: host_target_abi().to_string(),
        total_shards: num_shards as u32,
        publisher_ed25519_pk_hex: to_hex(publisher_sk.verifying_key().as_bytes()),
        shards: entries,
    };
    let manifest_path = out_dir.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    Ok(manifest)
}

fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?)
}

fn opt_bias_to_z64(b: &Option<Tensor>) -> Result<Option<Vec<u64>>> {
    match b {
        Some(t) => {
            let v = tensor_to_f32_vec(&t.to_dtype(DType::F32)?)?;
            Ok(Some(v.into_iter().map(|x| f64_to_z64(x as f64)).collect()))
        }
        None => Ok(None),
    }
}

fn write_opt_u64_vec(buf: &mut Vec<u8>, opt: &Option<Vec<u64>>) {
    match opt {
        Some(v) => {
            buf.push(1u8);
            buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        None => buf.push(0u8),
    }
}

fn read_opt_u64_vec(data: &[u8], off: &mut usize) -> Result<Option<Vec<u64>>> {
    ensure!(*off < data.len(), "opt u64 tag truncated");
    let tag = data[*off];
    *off += 1;
    if tag == 0 {
        return Ok(None);
    }
    ensure!(tag == 1 && *off + 4 <= data.len(), "opt u64 len truncated");
    let len = u32::from_le_bytes(data[*off..*off + 4].try_into()?) as usize;
    *off += 4;
    ensure!(*off + len * 8 <= data.len(), "opt u64 body truncated");
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let p = *off + i * 8;
        out.push(u64::from_le_bytes(data[p..p + 8].try_into()?));
    }
    *off += len * 8;
    Ok(Some(out))
}

/// Deterministic signing key helper for reproducible local builds/tests (production loads 0600 key file).
pub fn load_or_create_publisher_key(path: &Path) -> Result<SigningKey> {
    if path.exists() {
        let bytes = fs::read(path)?;
        ensure!(bytes.len() == 32, "expected 32-byte Ed25519 seed in {}", path.display());
        let arr: [u8; 32] = bytes.try_into().unwrap();
        return Ok(SigningKey::from_bytes(&arr));
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut seed = [0u8; 32];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut seed);
    let sk = SigningKey::from_bytes(&seed);
    fs::write(path, &seed)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(sk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::Q8RowMatrix;

    #[test]
    fn l0pksh02_roundtrip_signature_and_tamper_rejection() {
        let sk = SigningKey::from_bytes(&[0x55u8; 32]);
        let pk = sk.verifying_key().to_bytes();
        let dir = std::env::temp_dir().join(format!("l0pksh02-test-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        let shard_path = dir.join("test.l0pksh02");

        let arch = ModelArch {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            vocab_size: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
            model_type: "llama".into(),
            qkv_bias: false,
        };
        let mk = |r, c| QuantMatrix::Q8Row(Q8RowMatrix::quantize(&vec![0.1f32; r * c], r, c));
        let layer = CompiledLayer {
            layer_idx: 0,
            q_proj: mk(8, 8),
            k_proj: mk(8, 8),
            v_proj: mk(8, 8),
            q_bias_z64: None,
            k_bias_z64: None,
            v_bias_z64: None,
            o_proj: mk(8, 8),
            gate_proj: mk(16, 8),
            up_proj: mk(16, 8),
            down_proj: mk(8, 16),
        };
        let mut shard = CompiledShard {
            header: ShardHeader {
                format_version: PKSH_FORMAT_VERSION,
                artifact_id: String::new(),
                model_id: "test/tiny".into(),
                model_arch: arch,
                shard_index: 0,
                total_shards: 1,
                layer_start: 0,
                layer_end: 1,
                has_embedding: true,
                has_final_norm: true,
                has_lm_head: true,
                target_abi: host_target_abi().into(),
                quant_format: QuantFormat::Q8RowZ64,
                mpc_protocol: "pk_sealed_mpc2p_z64_v1".into(),
                fixed_point_frac_bits: ACT_FRAC_BITS,
                input_contract: TensorContract { dim: 16, repr: "dpf_or_z64".into() },
                output_contract: TensorContract { dim: 16, repr: "z64_logit_share".into() },
                kv_cache_layout: KvCacheLayout { num_layers: 1, num_kv_heads: 2, head_dim: 4, bytes_per_token_per_lane: 128 },
                preprocessing_req: PreprocessReq { beaver_muls_per_token: 64, truncations_per_token: 32, dcf_compares_per_token: 32 },
                supported_modes: vec!["serve".into(), "execute".into()],
                payload_sha256_hex: String::new(),
                publisher_ed25519_pk_hex: String::new(),
            },
            signature: [0u8; 64],
            embedding: Some(mk(16, 8)),
            layers: vec![layer],
            lm_head: Some(mk(16, 8)),
        };

        shard.sign_and_write(&sk, &shard_path).unwrap();
        let loaded = CompiledShard::load_verified(&shard_path, Some(&pk)).unwrap();
        assert_eq!(loaded.header.artifact_id, shard.header.artifact_id);
        assert_eq!(loaded.layers.len(), 1);

        // Wrong trusted publisher key MUST fail
        let wrong_pk = [0x99u8; 32];
        assert!(CompiledShard::load_verified(&shard_path, Some(&wrong_pk)).is_err());

        // Tampering 1 byte of weight payload MUST fail SHA-256 verification
        let mut raw = fs::read(&shard_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        let bad_path = dir.join("tampered.l0pksh02");
        fs::write(&bad_path, &raw).unwrap();
        assert!(CompiledShard::load_verified(&bad_path, Some(&pk)).is_err());

        // Resumable cache fetch + deduplication test
        let cache = ShardCache::new(dir.join("cache")).unwrap();
        let (p1, hit1, bytes1) = cache
            .fetch_resumable_from_path(&shard_path, &shard.header.artifact_id, Some(&pk), 64)
            .unwrap();
        assert!(!hit1 && bytes1 > 0 && p1.exists());
        let (_p2, hit2, bytes2) = cache
            .fetch_resumable_from_path(&shard_path, &shard.header.artifact_id, Some(&pk), 64)
            .unwrap();
        assert!(hit2 && bytes2 == 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
