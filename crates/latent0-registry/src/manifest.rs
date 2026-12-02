//! Experiment 6: the coordinator's authoritative MODEL REGISTRY.
//!
//! * Every model is identified by an immutable **model digest** (SHA-256 over the
//!   canonical manifest body). The body lists the exact source revision, the
//!   architecture, the kernel/protocol versions, the execution plan (by digest), every
//!   kernel tensor and every weight **shard**.
//! * Digests are over the **bytes the execution kernel consumes**: the quantised integer
//!   weights *and* their fixed-point scales, *after* RMSNorm-gain folding and the fused
//!   product matrices — not the original safetensors (whose hashes are recorded too).
//! * The manifest is signed with the coordinator's **Ed25519** key (domain-separated).
//!   The signing key lives in `.latent0/coordinator-ed25519.key` (0600) and is used only
//!   by `registry register`; sessions and workers only ever see the public key.
//!
//! Canonical serialisation: JSON with lexicographically sorted object keys, no
//! whitespace, UTF-8, integers only (floats are carried as decimal strings). The same
//! manifest therefore always yields the same bytes, digest and signature
//! (`canonical_roundtrip` test).

use crate::{PROTOCOL, canonical, digest_str, hex, parse_digest, sha256, unhex};
use anyhow::{Context, Result, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use latent0_kernel::{QMatrix, set_wbits_for_cols, wbits};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const MANIFEST_SCHEMA: &str = "latent0.manifest.v1";
pub const PLAN_SCHEMA: &str = "latent0.plan.v1";
pub const CLIENT_BUNDLE_SCHEMA: &str = "latent0.client-bundle.v1";
pub const CLIENT_LITE_BUNDLE_SCHEMA: &str = "latent0.client-lite-bundle.v1";
pub const VERIFIER_META_SCHEMA: &str = "latent0.verifier-meta.v1";
const KERNEL: &str = "latent0-limb-f64-exact/1";
const SIG_DOMAIN: &[u8] = b"latent0/manifest-signature/v1\0";
const CLIENT_BUNDLE_SIG_DOMAIN: &[u8] = b"latent0/client-bundle/v1\0";
const VERIFIER_META_SIG_DOMAIN: &[u8] = b"latent0/verifier-meta/v1\0";

// ------------------------------------------------------------------ manifest types

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    /// exact upstream revision (Hugging Face commit of the snapshot)
    pub revision: String,
    pub source_files: Vec<SourceFile>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeArch {
    pub experts: u64,
    pub expert_inter: u64,
    pub shared: u64,
    pub dense_layers: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Architecture {
    pub family: String,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub vocab_size: u64,
    pub rope_theta: String,
    pub rms_norm_eps: String,
    /// multi-head latent attention (GLM-5 / DeepSeek): op 0 is stage 1, `[q_a (or q_proj) | kv_a_proj_with_mqa]`
    /// with these row widths; the expansion runs on the client. Absent for other models, so their
    /// manifests (and digests) are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mla_stage1: Option<MlaStage1>,
    /// Mixture-of-Experts layout metadata, used for expert-aligned shard cutting (`max:BYTES`).
    /// Absent for dense models so their manifests and digests are completely unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeArch>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlaStage1 {
    /// rows of q_a_proj (or of q_proj when the model has no q low-rank)
    pub q_rows: u64,
    /// whether those rows are q_a_proj (true) or q_proj (false)
    pub q_lora: bool,
    /// rows of kv_a_proj_with_mqa (kv_lora_rank + qk_rope_head_dim)
    pub kv_rows: u64,
}

fn default_norms_folded() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelInfo {
    pub protocol: String,
    pub kernel: String,
    pub field_modulus: String,
    /// "i16-per-row-pow2" (default), "q4-g32-pow2", or "i32-global-pow2"
    pub weight_format: String,
    pub fused_rounds: bool,
    pub wbits: i64,
    /// how shards were cut ("max:BYTES" size-targeted packing (default), "op", "layer", "rows:K", "cols:K")
    pub granularity: String,
    /// Whether RMSNorm gains are folded into linear weights (`true` for i16/i32; omitted from
    /// canonical JSON when `true` for 100% digest compatibility with existing manifests; `false`
    /// for `q4-g32-pow2`, where the client applies public RMSNorm gains before secret sharing).
    #[serde(default = "default_norms_folded", skip_serializing_if = "is_true")]
    pub norms_folded: bool,
}

/// One matrix exactly as a party's kernel consumes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    /// e.g. "layers.12.qkv", "layers.12.fused_gu_o", "lm_head"
    pub name: String,
    pub layer: u64,
    /// index in the party's per-layer matrix list (0 qkv, 1 o, 2 gu, 3 down, 4 gu·o, 5 qkv'·down)
    pub index: u64,
    pub rows: u64,
    pub cols: u64,
    /// "i16" | "i32", little-endian, row-major
    pub dtype: String,
    pub byte_order: String,
    /// power-of-two fixed-point scale: per row (i16) or global (i32)
    pub scale: String,
    pub frac: i64,
    pub align_delta: Option<i64>,
    /// SHA-256 over the full tensor payload (scales + weights)
    pub tensor_digest: String,
    /// SHA-256 over the scale bytes and scale parameters
    pub quantization_digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Region {
    pub tensor: String,
    pub rows: [u64; 2],
    pub cols: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardMeta {
    /// SHA-256 of the canonical JSON of this record with `shard_digest` = ""
    pub shard_digest: String,
    /// human/operation name, e.g. "layers.12.q_proj"
    pub operation: String,
    pub model: String,
    pub revision: String,
    pub regions: Vec<Region>,
    pub dtype: String,
    pub payload_bytes: u64,
    pub payload_digest: String,
    pub quantization_digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanOp {
    pub layer: u64,
    pub op: u64,
    pub name: String,
    pub inputs: Vec<String>,
    pub tensors: Vec<String>,
    pub output: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub schema: String,
    pub protocol: String,
    pub fused_rounds: bool,
    pub ops: Vec<PlanOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SigningInfo {
    pub algorithm: String,
    pub key_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBody {
    pub schema: String,
    pub model: ModelInfo,
    pub architecture: Architecture,
    pub kernel: KernelInfo,
    pub execution_plan: ExecutionPlan,
    pub execution_plan_digest: String,
    pub tensors: Vec<TensorMeta>,
    pub shards: Vec<ShardMeta>,
    pub signing: SigningInfo,
}

/// What is stored and sent: the body, its digest (= the model digest) and the signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedManifest {
    pub body: ManifestBody,
    pub model_digest: String,
    /// hex Ed25519 signature over SIG_DOMAIN || canonical(body)
    pub signature: String,
}

/// A manifest whose signature and digests have been checked.
#[derive(Debug, Clone)]
pub struct Verified {
    pub m: SignedManifest,
    pub tensor_ix: HashMap<String, usize>,
    pub shard_ix: HashMap<String, usize>,
}

pub fn key_id(pk: &VerifyingKey) -> String {
    hex(&sha256(pk.as_bytes())[..8])
}

impl ManifestBody {
    pub fn digest(&self) -> Result<String> {
        Ok(digest_str(&canonical(self)?))
    }
}

pub fn plan_digest(p: &ExecutionPlan) -> Result<String> {
    Ok(digest_str(&canonical(p)?))
}

pub fn shard_digest(s: &ShardMeta) -> Result<String> {
    let mut c = s.clone();
    c.shard_digest = String::new();
    Ok(digest_str(&canonical(&c)?))
}

pub fn sign_manifest(body: ManifestBody, sk: &SigningKey) -> Result<SignedManifest> {
    let bytes = canonical(&body)?;
    let mut msg = SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    let sig = sk.sign(&msg);
    Ok(SignedManifest {
        model_digest: digest_str(&bytes),
        body,
        signature: hex(&sig.to_bytes()),
    })
}

/// Verify signature, model digest, plan digest and every shard digest. Anything that does
/// not match the coordinator's signature is rejected.
/// One content-addressed file in a thin client bundle (`config.json`, `tokenizer.json`,
/// `model.safetensors` containing only embeddings/norms/biases/routers/MLA-client tensors).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientBundleFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// Signed reference to the raw row-major `embed_tokens` table held by piece-0 workers
/// for cryptographically private DPF-PIR remote embedding lookup (`0 B` downloaded by clients).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedTableMeta {
    pub vocab_size: u32,
    pub hidden_size: u32,
    /// Storage element format (`"bf16"`, 2 bytes per element, row-major `[vocab_size, hidden_size]`).
    pub dtype: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientBundleBody {
    pub schema: String,
    pub model_digest: String,
    pub model_id: String,
    pub signing: SigningInfo,
    pub files: Vec<ClientBundleFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_table: Option<EmbedTableMeta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedClientBundle {
    pub body: ClientBundleBody,
    pub signature: String,
}

pub fn sign_client_bundle(body: ClientBundleBody, sk: &SigningKey) -> Result<SignedClientBundle> {
    let bytes = canonical(&body)?;
    let mut msg = CLIENT_BUNDLE_SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    let sig = sk.sign(&msg);
    Ok(SignedClientBundle {
        body,
        signature: hex(&sig.to_bytes()),
    })
}

pub fn verify_client_bundle(
    bundle: &SignedClientBundle,
    expected_model_digest: &str,
    pk: &VerifyingKey,
) -> Result<()> {
    ensure!(
        bundle.body.schema == CLIENT_BUNDLE_SCHEMA || bundle.body.schema == CLIENT_LITE_BUNDLE_SCHEMA,
        "unknown client bundle schema {}",
        bundle.body.schema
    );
    ensure!(
        bundle.body.model_digest == expected_model_digest,
        "client bundle model_digest mismatch"
    );
    ensure!(
        bundle.body.signing.algorithm == "ed25519" && bundle.body.signing.key_id == key_id(pk),
        "client bundle signed by an unknown key"
    );
    let bytes = canonical(&bundle.body)?;
    let sig = Signature::from_slice(&unhex(&bundle.signature)?).context("bad client bundle signature encoding")?;
    let mut msg = CLIENT_BUNDLE_SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    pk.verify(&msg, &sig)
        .map_err(|_| anyhow::anyhow!("client bundle signature invalid"))?;
    for f in &bundle.body.files {
        ensure!(
            !f.name.is_empty() && !f.name.contains('/') && !f.name.contains(".."),
            "invalid client bundle file name {:?}",
            f.name
        );
        let _ = parse_digest(&f.sha256)?;
    }
    Ok(())
}

/// Public, model-only verifier metadata envelope signed at registration time (scales, row scales,
/// weight bit-widths, alignment deltas, max row norms). Contains ZERO secret randomness; lets
/// cold verifiers skip scanning 14–143 GB of shards to recompute deterministic public metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifierMetaBody {
    pub schema: String,
    pub model_digest: String,
    pub execution_plan_digest: String,
    pub signing: SigningInfo,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedVerifierMeta {
    pub body: VerifierMetaBody,
    pub signature: String,
}

pub fn sign_verifier_meta(body: VerifierMetaBody, sk: &SigningKey) -> Result<SignedVerifierMeta> {
    let bytes = canonical(&body)?;
    let mut msg = VERIFIER_META_SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    let sig = sk.sign(&msg);
    Ok(SignedVerifierMeta {
        body,
        signature: hex(&sig.to_bytes()),
    })
}

pub fn verify_verifier_meta(
    meta: &SignedVerifierMeta,
    expected_model_digest: &str,
    expected_plan_digest: &str,
    pk: &VerifyingKey,
) -> Result<()> {
    ensure!(
        meta.body.schema == VERIFIER_META_SCHEMA,
        "unknown verifier meta schema {}",
        meta.body.schema
    );
    ensure!(
        meta.body.model_digest == expected_model_digest,
        "verifier meta model_digest mismatch"
    );
    ensure!(
        meta.body.execution_plan_digest == expected_plan_digest,
        "verifier meta execution_plan_digest mismatch"
    );
    ensure!(
        meta.body.signing.algorithm == "ed25519" && meta.body.signing.key_id == key_id(pk),
        "verifier meta signed by an unknown key"
    );
    let _ = parse_digest(&meta.body.sha256)?;
    let bytes = canonical(&meta.body)?;
    let sig = Signature::from_slice(&unhex(&meta.signature)?).context("bad verifier meta signature encoding")?;
    let mut msg = VERIFIER_META_SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    pk.verify(&msg, &sig)
        .map_err(|_| anyhow::anyhow!("verifier meta signature invalid"))?;
    Ok(())
}

pub fn verify_manifest(m: &SignedManifest, pk: &VerifyingKey) -> Result<Verified> {
    ensure!(m.body.schema == MANIFEST_SCHEMA, "unknown manifest schema");
    ensure!(
        m.body.kernel.protocol == PROTOCOL && m.body.execution_plan.protocol == PROTOCOL,
        "manifest is for protocol {}, this build speaks {PROTOCOL}",
        m.body.kernel.protocol
    );
    ensure!(
        m.body.signing.algorithm == "ed25519" && m.body.signing.key_id == key_id(pk),
        "manifest signed by an unknown key"
    );
    let bytes = canonical(&m.body)?;
    let sig = Signature::from_slice(&unhex(&m.signature)?).context("bad signature encoding")?;
    let mut msg = SIG_DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    pk.verify(&msg, &sig)
        .map_err(|_| anyhow::anyhow!("manifest signature invalid"))?;
    ensure!(
        digest_str(&bytes) == m.model_digest,
        "model digest does not match the manifest body"
    );
    ensure!(
        plan_digest(&m.body.execution_plan)? == m.body.execution_plan_digest,
        "execution plan digest mismatch"
    );
    let mut shard_ix = HashMap::new();
    for (i, s) in m.body.shards.iter().enumerate() {
        ensure!(
            shard_digest(s)? == s.shard_digest,
            "shard digest mismatch for {}",
            s.operation
        );
        shard_ix.insert(s.shard_digest.clone(), i);
    }
    let tensor_ix = m
        .body
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    Ok(Verified {
        m: m.clone(),
        tensor_ix,
        shard_ix,
    })
}

// ------------------------------------------------------------------ kernel bytes

pub fn tensor_name(layer: usize, index: usize, nl: usize) -> String {
    if layer == nl {
        return "lm_head".into();
    }
    let r = ["qkv", "o", "gu", "down", "fused_gu_o", "fused_qkvnext_down"][index];
    format!("layers.{layer}.{r}")
}

/// Payload bytes of a rectangular region of a kernel matrix:
/// - `q4_g128`: row_fracs (i32 LE per row) || group_scales (u16 LE per row×group) || packed nibbles
/// - `i16`: row_fracs (i32 LE per row) || row-major i16 LE weights
/// - `i32`: row-major i32 LE weights
pub fn region_bytes(q: &QMatrix, rows: [usize; 2], cols: [usize; 2]) -> Vec<u8> {
    if let Some(ref q4m) = q.q4 {
        return q4m
            .region_bytes(q.row_frac.as_ref().expect("q4 requires row_frac"), rows, cols)
            .expect("valid q4 region");
    }
    let mut b = Vec::new();
    if let Some(rf) = &q.row_frac {
        for r in rows[0]..rows[1] {
            b.extend_from_slice(&rf[r].to_le_bytes());
        }
        for r in rows[0]..rows[1] {
            for c in cols[0]..cols[1] {
                b.extend_from_slice(&q.w16[r * q.cols + c].to_le_bytes());
            }
        }
    } else {
        for r in rows[0]..rows[1] {
            for c in cols[0]..cols[1] {
                b.extend_from_slice(&q.w[r * q.cols + c].to_le_bytes());
            }
        }
    }
    b
}

fn quant_digest(q: &QMatrix, rows: [usize; 2], cols: [usize; 2]) -> Result<String> {
    if let Some(ref q4m) = q.q4 {
        let g0 = cols[0] / latent0_kernel::Q4_GROUP_SIZE;
        let ng = (cols[1] - cols[0]).div_ceil(latent0_kernel::Q4_GROUP_SIZE);
        let mut b = canonical(&serde_json::json!({
            "scale": "per-row-pow2-g128-u16",
            "group_size": latent0_kernel::Q4_GROUP_SIZE,
            "max_scale": latent0_kernel::Q4_MAX_SCALE,
            "frac": q.frac,
            "align_delta": q.align_delta,
            "rows": [rows[0], rows[1]],
            "cols": [cols[0], cols[1]],
        }))?;
        let rf = q.row_frac.as_ref().context("q4 missing row_frac")?;
        for r in rows[0]..rows[1] {
            b.extend_from_slice(&rf[r].to_le_bytes());
        }
        for r in rows[0]..rows[1] {
            for g in 0..ng {
                b.extend_from_slice(&q4m.group_scale(r, g0 + g).to_le_bytes());
            }
        }
        return Ok(digest_str(&b));
    }
    let mut b = canonical(&serde_json::json!({
        "scale": if q.row_frac.is_some() { "per-row-pow2" } else { "global-pow2" },
        "frac": q.frac, "align_delta": q.align_delta, "rows": [rows[0], rows[1]],
    }))?;
    if let Some(rf) = &q.row_frac {
        for r in rows[0]..rows[1] {
            b.extend_from_slice(&rf[r].to_le_bytes());
        }
    }
    Ok(digest_str(&b))
}

/// `digest_str(&region_bytes(q, all rows, all cols))`, hashed row by row: no full copy (a GLM-5
/// gate|up is 13 GB).
fn tensor_digest(q: &QMatrix) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    if let Some(ref q4m) = q.q4 {
        let rf = q.row_frac.as_ref().expect("q4 requires row_frac");
        for f in rf.iter().take(q.rows) {
            h.update(f.to_le_bytes());
        }
        match &q4m.storage {
            latent0_kernel::Q4Storage::RowMajor { scales, packed } => {
                let mut sb = Vec::with_capacity(q4m.n_groups * 2);
                for r in 0..q.rows {
                    sb.clear();
                    for &m in &scales[r * q4m.n_groups..(r + 1) * q4m.n_groups] {
                        sb.extend_from_slice(&m.to_le_bytes());
                    }
                    h.update(&sb);
                }
                for c in packed.chunks(1 << 20) {
                    h.update(c);
                }
            }
            latent0_kernel::Q4Storage::Packed4x32 { .. } => {
                let all = q4m.region_bytes(rf, [0, q.rows], [0, q.cols]).expect("q4 region");
                // region_bytes starts with row_fracs; skip them since we already hashed them
                h.update(&all[q.rows * 4..]);
            }
        }
        return format!("sha256:{}", hex(&h.finalize()));
    }
    let mut row = Vec::with_capacity(q.cols * 4);
    if let Some(rf) = &q.row_frac {
        for f in rf.iter().take(q.rows) {
            h.update(f.to_le_bytes());
        }
        for r in 0..q.rows {
            row.clear();
            for c in 0..q.cols {
                row.extend_from_slice(&q.w16[r * q.cols + c].to_le_bytes());
            }
            h.update(&row);
        }
    } else {
        for r in 0..q.rows {
            row.clear();
            for c in 0..q.cols {
                row.extend_from_slice(&q.w[r * q.cols + c].to_le_bytes());
            }
            h.update(&row);
        }
    }
    format!("sha256:{}", hex(&h.finalize()))
}

fn tensor_meta(name: &str, layer: usize, index: usize, q: &QMatrix) -> Result<TensorMeta> {
    let is_q4 = q.is_q4();
    let per_row = q.row_frac.is_some();
    Ok(TensorMeta {
        name: name.into(),
        layer: layer as u64,
        index: index as u64,
        rows: q.rows as u64,
        cols: q.cols as u64,
        dtype: q.dtype_str().into(),
        byte_order: "little-endian".into(),
        scale: if is_q4 {
            "per-row-pow2-g128-u16"
        } else if per_row {
            "per-row-pow2"
        } else {
            "global-pow2"
        }
        .into(),
        frac: q.frac as i64,
        align_delta: q.align_delta.map(|d| d as i64),
        tensor_digest: tensor_digest(q),
        quantization_digest: quant_digest(q, [0, q.rows], [0, q.cols])?,
    })
}

/// Named row sub-ranges (individual projections) of a kernel matrix.
fn op_parts(
    index: usize,
    layer: usize,
    nl: usize,
    q: &QMatrix,
    cfg: &Architecture,
) -> Vec<(String, [usize; 2])> {
    if layer == nl {
        return vec![("lm_head".into(), [0, q.rows])];
    }
    let p = format!("layers.{layer}.");
    // q width = heads × head_dim (equals hidden_size except with an explicit head_dim, Qwen3)
    let (d, kv, inter) = (
        cfg.num_attention_heads as usize * cfg.head_dim as usize,
        cfg.num_key_value_heads as usize * cfg.head_dim as usize,
        cfg.intermediate_size as usize,
    );
    match index {
        0 if cfg.mla_stage1.is_some() => {
            let m = cfg.mla_stage1.unwrap();
            let qn = if m.q_lora { "q_a_proj" } else { "q_proj" };
            let (qr, kr) = (m.q_rows as usize, m.kv_rows as usize);
            vec![(format!("{p}self_attn.{qn}"), [0, qr]), (format!("{p}self_attn.kv_a_proj_with_mqa"), [qr, qr + kr])]
        }
        0 => vec![
            (format!("{p}q_proj"), [0, d]),
            (format!("{p}k_proj"), [d, d + kv]),
            (format!("{p}v_proj"), [d + kv, d + 2 * kv]),
        ],
        1 => vec![(format!("{p}o_proj"), [0, q.rows])],
        2 => vec![
            (format!("{p}gate_proj"), [0, inter]),
            (format!("{p}up_proj"), [inter, 2 * inter]),
        ],
        3 => vec![(format!("{p}down_proj"), [0, q.rows])],
        4 => vec![
            (format!("{p}fused.gate_proj_x_o_proj"), [0, inter]),
            (format!("{p}fused.up_proj_x_o_proj"), [inter, 2 * inter]),
        ],
        _ => vec![(format!("{p}fused.next_qkv_x_down_proj"), [0, q.rows])],
    }
}

pub fn execution_plan(nl: usize, fused: bool) -> ExecutionPlan {
    let mut ops = Vec::new();
    let t = |l: usize, i: usize| tensor_name(l, i, nl);
    for l in 0..nl {
        if fused {
            if l == 0 {
                ops.push(PlanOp {
                    layer: 0,
                    op: 0,
                    name: "layer.0.qkv".into(),
                    inputs: vec!["rmsnorm(h)".into()],
                    tensors: vec![t(0, 0)],
                    output: "qkv".into(),
                });
            }
            ops.push(PlanOp {
                layer: l as u64,
                op: 4,
                name: format!("layer.{l}.round_a"),
                inputs: vec!["attn".into(), "h".into()],
                tensors: vec![t(l, 1), t(l, 4), t(l, 2)],
                output: "[o_proj·attn | (gu·o)·attn + gu·h]".into(),
            });
            if l + 1 < nl {
                ops.push(PlanOp {
                    layer: l as u64,
                    op: 5,
                    name: format!("layer.{l}.round_b"),
                    inputs: vec!["silu(gate)*up".into(), "h".into()],
                    tensors: vec![t(l, 3), t(l, 5), t(l + 1, 0)],
                    output: "[down·m | (qkv'·down)·m + qkv'·h]".into(),
                });
            } else {
                ops.push(PlanOp {
                    layer: l as u64,
                    op: 3,
                    name: format!("layer.{l}.down"),
                    inputs: vec!["silu(gate)*up".into()],
                    tensors: vec![t(l, 3)],
                    output: "down·m".into(),
                });
            }
            // Plain per-layer maps over the same signed tensors: compute-bound prefill runs
            // them (4 rounds/layer, ≈half the arithmetic of the fused products); latency-bound
            // decode keeps the fused rounds.
            for (op, nm) in ["qkv", "o", "gu", "down"].iter().enumerate() {
                if (l == 0 && op == 0) || (l + 1 == nl && op == 3) {
                    continue; // already in the plan above
                }
                ops.push(PlanOp {
                    layer: l as u64,
                    op: op as u64,
                    name: format!("layer.{l}.{nm}"),
                    inputs: vec!["x".into()],
                    tensors: vec![t(l, op)],
                    output: (*nm).into(),
                });
            }
        } else {
            for (op, nm) in ["qkv", "o", "gu", "down"].iter().enumerate() {
                ops.push(PlanOp {
                    layer: l as u64,
                    op: op as u64,
                    name: format!("layer.{l}.{nm}"),
                    inputs: vec!["x".into()],
                    tensors: vec![t(l, op)],
                    output: (*nm).into(),
                });
            }
        }
    }
    ops.push(PlanOp {
        layer: nl as u64,
        op: 0,
        name: "lm_head".into(),
        inputs: vec!["rmsnorm(h)".into()],
        tensors: vec![t(nl, 0)],
        output: "logits".into(),
    });
    ExecutionPlan {
        schema: PLAN_SCHEMA.into(),
        protocol: PROTOCOL.into(),
        fused_rounds: fused,
        ops,
    }
}

/// Tensors a party needs for (layer, op) — `layer == nl` is the LM head.
pub fn op_tensors(plan: &ExecutionPlan, layer: usize, op: usize) -> Vec<String> {
    let nl = plan.ops.last().map(|o| o.layer as usize).unwrap_or(0);
    let op = if layer == nl { 0 } else { op };
    plan.ops
        .iter()
        .find(|o| o.layer as usize == layer && o.op as usize == op)
        .map(|o| o.tensors.clone())
        .unwrap_or_default()
}

// ------------------------------------------------------------------ store

/// The coordinator's on-disk registry: `manifests/<hex>.json`, `shards/<hex>` payloads,
/// `aliases.json` (model id -> digest, coordinator-side convenience only) and
/// `coordinator.pub`.
pub struct Store {
    pub dir: PathBuf,
    /// content-addressed shard CDN (for now a directory: `<cdn>/shards/<hex>`), served to
    /// workers as `file://<cdn>`; integrity comes from the signed digests, not the transport
    pub cdn: PathBuf,
    /// the coordinator's own authoritative copy (`<dir>/cdn`); the verifier's reference
    /// matrices are read from here, never from the (possibly mirrored / tampered) CDN
    pub origin: PathBuf,
}

pub fn default_dir() -> PathBuf {
    std::env::var_os("LATENT0_REGISTRY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".latent0-registry"))
}

pub fn signing_key_path() -> PathBuf {
    std::env::var_os("LATENT0_COORDINATOR_KEY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".latent0/coordinator-ed25519.key"))
}

/// Load (or create, mode 0600) the coordinator signing key. Only `registry register` calls this.
pub fn load_or_create_signing_key(path: &Path) -> Result<SigningKey> {
    if let Ok(b) = std::fs::read(path) {
        ensure!(b.len() == 32, "bad coordinator key file");
        return Ok(SigningKey::from_bytes(&b.try_into().unwrap()));
    }
    let mut seed = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut f = crate::create_private_file(path)?;
    f.write_all(&seed)?;
    f.sync_all()?;
    Ok(SigningKey::from_bytes(&seed))
}

impl Store {
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        let cdn = std::env::var_os("LATENT0_CDN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| dir.join("cdn"));
        Self::open_with_cdn(dir, cdn)
    }
    pub fn open_with_cdn(dir: impl Into<PathBuf>, cdn: impl Into<PathBuf>) -> Result<Self> {
        let (dir, cdn) = (dir.into(), cdn.into());
        std::fs::create_dir_all(dir.join("manifests"))?;
        std::fs::create_dir_all(dir.join("cdn").join("shards"))?;
        std::fs::create_dir_all(cdn.join("shards"))?;
        let cdn = std::fs::canonicalize(&cdn)?;
        let origin = std::fs::canonicalize(dir.join("cdn"))?;
        Ok(Self { dir, cdn, origin })
    }
    pub fn cdn_shard_path(&self, d: &str) -> Result<PathBuf> {
        Ok(self.cdn.join("shards").join(hex(&parse_digest(d)?)))
    }
    /// Base URL workers download shards from.
    pub fn cdn_url(&self) -> String {
        if let Ok(url) = std::env::var("LATENT0_CDN_URL") {
            let trimmed = url.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        format!("file://{}", self.cdn.display())
    }
    pub fn manifest_path(&self, d: &str) -> Result<PathBuf> {
        Ok(self
            .dir
            .join("manifests")
            .join(format!("{}.json", hex(&parse_digest(d)?))))
    }
    pub fn client_bundle_path(&self, model_digest: &str) -> Result<PathBuf> {
        Ok(self
            .dir
            .join("clients")
            .join(format!("{}.json", hex(&parse_digest(model_digest)?))))
    }
    pub fn client_lite_bundle_path(&self, model_digest: &str) -> Result<PathBuf> {
        Ok(self
            .dir
            .join("clients")
            .join(format!("{}.lite.json", hex(&parse_digest(model_digest)?))))
    }
    pub fn client_blob_path(&self, sha256_digest: &str) -> Result<PathBuf> {
        Ok(self
            .cdn
            .join("clients")
            .join(hex(&parse_digest(sha256_digest)?)))
    }
    pub fn verifier_meta_path(&self, model_digest: &str) -> Result<PathBuf> {
        Ok(self
            .dir
            .join("verifier-meta")
            .join(format!("{}.json", hex(&parse_digest(model_digest)?))))
    }
    pub fn public_key(&self) -> Result<VerifyingKey> {
        let b = std::fs::read(self.dir.join("coordinator.pub"))
            .context("registry has no coordinator.pub (run `latent0-ckks registry register`)")?;
        VerifyingKey::from_bytes(
            &unhex(std::str::from_utf8(&b)?.trim())?
                .try_into()
                .map_err(|_| anyhow::anyhow!("bad key"))?,
        )
        .context("bad coordinator key")
    }
    pub fn aliases(&self) -> BTreeMap<String, String> {
        std::fs::read(self.dir.join("aliases.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }
    /// Model digest registered for `alias` (`model id` + kernel config).
    pub fn resolve(&self, alias: &str) -> Result<String> {
        self.aliases().get(alias).cloned().with_context(|| {
            format!("model {alias} is not registered (run `latent0-ckks registry register`)")
        })
    }
    pub fn manifest_bytes(&self, digest: &str) -> Result<Vec<u8>> {
        std::fs::read(self.manifest_path(digest)?).with_context(|| format!("no manifest {digest}"))
    }
    pub fn load_verified(&self, digest: &str) -> Result<Verified> {
        let m: SignedManifest = serde_json::from_slice(&self.manifest_bytes(digest)?)?;
        ensure!(
            m.model_digest == digest,
            "stored manifest has a different digest"
        );
        verify_manifest(&m, &self.public_key()?)
    }
}

/// Whether native packed INT4 (`q4_g128`) mode is selected via environment (`LATENT0_SS_Q4=1`).
pub fn q4_enabled() -> bool {
    std::env::var("LATENT0_SS_Q4").as_deref() == Ok("1")
}

/// Alias of a model under an explicit kernel & quantization format.
pub fn alias_fmt(model_id: &str, fused: bool, i32w: bool, q4: bool) -> String {
    let suffix = if i32w {
        "-i32"
    } else if q4 {
        "-q4"
    } else {
        ""
    };
    format!(
        "{model_id}#{}{suffix}",
        if fused { "fused" } else { "unfused" },
    )
}

/// Alias of a model under a kernel configuration (distinct revisions / formats never collide).
pub fn alias(model_id: &str, fused: bool, i32w: bool) -> String {
    alias_fmt(model_id, fused, i32w, !i32w && q4_enabled())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn file_sha256(path: &Path) -> Result<(u64, String)> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = 0u64;
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
        n += k as u64;
    }
    Ok((n, format!("sha256:{}", hex(&h.finalize()))))
}

#[derive(Debug, Serialize)]
pub struct RegisterReport {
    pub model_digest: String,
    pub alias: String,
    pub tensors: usize,
    pub shards: usize,
    pub kernel_bytes: u64,
    pub new_shard_bytes: u64,
    pub prepare_s: f64,
    pub source_hash_s: f64,
}

/// Register a model: quantise exactly as the party kernel does, cut shards, write the
/// payloads content-addressed, sign the manifest. Idempotent (same bytes, same digest).
pub fn register_stream(
    store: &Store,
    model_id: &str,
    revision: String,
    source_files: Vec<SourceFile>,
    architecture: Architecture,
    fused: bool,
    i32w: bool,
    granularity: &str,
    sk: &SigningKey,
    source_hash_s: f64,
    mut stream: impl FnMut(&mut dyn FnMut(usize, usize, Vec<QMatrix>) -> Result<()>) -> Result<()>,
) -> Result<RegisterReport> {
    let t0 = std::time::Instant::now();
    let nl = architecture.num_layers as usize;
    let (mut tensors, mut shards) = (Vec::new(), Vec::new());
    let (mut kernel_bytes, mut new_bytes) = (0u64, 0u64);
    let gran = granularity.to_string();
    let (kind, k): (&str, usize) = match gran.split_once(':') {
        Some((a, b)) => (a, b.parse().context("granularity k")?),
        None => (gran.as_str(), 1),
    };
    ensure!(
        ["max", "op", "layer", "rows", "cols"].contains(&kind) && k >= 1,
        "granularity must be max:BYTES | op | layer | rows:K | cols:K"
    );
    // a region = a rectangle of one kernel tensor, already serialised
    struct Part {
        tensor: String,
        rows: [usize; 2],
        cols: [usize; 2],
        bytes: Vec<u8>,
        qd: String,
        dtype: &'static str,
    }
    let part = |name: &str, q: &QMatrix, r: [usize; 2], c: [usize; 2]| -> Result<Part> {
        Ok(Part {
            tensor: name.into(),
            rows: r,
            cols: c,
            bytes: region_bytes(q, r, c),
            qd: quant_digest(q, r, c)?,
            dtype: q.dtype_str(),
        })
    };
    let mut write_shard =
        |op: String, regions: Vec<Part>, shards: &mut Vec<ShardMeta>| -> Result<()> {
            ensure!(!regions.is_empty(), "empty shard");
            let mut payload = Vec::with_capacity(regions.iter().map(|p| p.bytes.len()).sum());
            let mut qd = Vec::new();
            for p in &regions {
                payload.extend_from_slice(&p.bytes);
                qd.extend_from_slice(p.qd.as_bytes());
            }
            let mut s = ShardMeta {
                shard_digest: String::new(),
                operation: op,
                model: model_id.into(),
                revision: revision.clone(),
                regions: regions
                    .iter()
                    .map(|p| Region {
                        tensor: p.tensor.clone(),
                        rows: [p.rows[0] as u64, p.rows[1] as u64],
                        cols: [p.cols[0] as u64, p.cols[1] as u64],
                    })
                    .collect(),
                dtype: regions[0].dtype.into(),
                payload_bytes: payload.len() as u64,
                payload_digest: crate::payload_digest(&payload),
                quantization_digest: digest_str(&qd),
            };
            s.shard_digest = shard_digest(&s)?;
            let p = store.cdn_shard_path(&s.shard_digest)?;
            let fresh = std::fs::metadata(&p)
                .map(|m| m.len() != payload.len() as u64)
                .unwrap_or(true);
            if fresh {
                atomic_write(&p, &payload)?;
                new_bytes += payload.len() as u64;
            }
            kernel_bytes += payload.len() as u64;
            shards.push(s);
            Ok(())
        };
    let pack_name = |regs: &[Part]| {
        format!(
            "pack[{}]",
            regs.iter()
                .map(|p| format!("{}[{}..{}]", p.tensor, p.rows[0], p.rows[1]))
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    // size-targeted packing (`max:BYTES`): row blocks of a tensor are appended to the open
    // shard until the next one would push it past the target; tensors larger than the target
    // are cut into row blocks of at most the target. Shards come out close to the target size.
    let mut open: Vec<Part> = Vec::new();
    let mut open_bytes = 0usize;
    // `layer` granularity: one shard per layer, also when a layer arrives in parts
    let mut layer_regions: Vec<Part> = Vec::new();
    let mut regions_layer = usize::MAX;
    // Expert-aligned MoE sharding (`max:BYTES` on unfused MoE models):
    // When `layers.{l}.gu` (index 2) arrives on an MoE layer (`l >= dense_layers`), we slice it
    // along exact expert boundaries and hold the serialized `Part`s until `layers.{l}.down`
    // (index 3) arrives next. Each routed expert group then gets its own co-located shard
    // containing `[gu_gate, gu_up, down_cols]`, and any shared expert gets its own dedicated
    // `.expert.shared` shard. Attention (`qkv`, `o`) shards never mix with routed experts.
    struct PendingMoeGu {
        layer: usize,
        per_shard: usize,
        routed_groups: Vec<(usize, usize, Part, Part)>,
        shared: Option<(Part, Part)>,
    }
    let mut pending_moe_gu: Option<PendingMoeGu> = None;
    let flush_open = |open: &mut Vec<Part>, open_bytes: &mut usize, shards: &mut Vec<ShardMeta>, write_shard: &mut dyn FnMut(String, Vec<Part>, &mut Vec<ShardMeta>) -> Result<()>| -> Result<()> {
        if !open.is_empty() {
            let regs = std::mem::take(open);
            write_shard(pack_name(&regs), regs, shards)?;
            *open_bytes = 0;
        }
        Ok(())
    };
    let moe_cfg = architecture.moe.filter(|m| {
        !fused
            && m.experts > 0
            && m.expert_inter > 0
            && (m.expert_inter as usize) % latent0_kernel::Q4_GROUP_SIZE == 0
    });
    let flush_layer = |l: usize, regions: &mut Vec<Part>, shards: &mut Vec<ShardMeta>, write_shard: &mut dyn FnMut(String, Vec<Part>, &mut Vec<ShardMeta>) -> Result<()>| -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        let op = if l == nl { "lm_head".to_string() } else { format!("layers.{l}") };
        write_shard(op, std::mem::take(regions), shards)
    };
    stream(&mut |layer, first, mats| {
        if kind == "layer" && layer != regions_layer {
            flush_layer(regions_layer, &mut layer_regions, &mut shards, &mut write_shard)?;
            regions_layer = layer;
        }
        for (j, q) in mats.iter().enumerate() {
            let index = first + j;
            let name = tensor_name(layer, index, nl);
            tensors.push(tensor_meta(&name, layer, index, q)?);
            let full = ([0, q.rows], [0, q.cols]);
            match kind {
                "max" => {
                    let is_moe_layer = moe_cfg.is_some_and(|m| layer < nl && layer >= m.dense_layers as usize);
                    if is_moe_layer && index == 2 {
                        // Flush any open backbone (`qkv`, `o`) shard before routed experts.
                        flush_open(&mut open, &mut open_bytes, &mut shards, &mut write_shard)?;
                        let m = moe_cfg.unwrap();
                        let e_cnt = m.experts as usize;
                        let ei = m.expert_inter as usize;
                        let inter = q.rows / 2;
                        let routed_end = e_cnt * ei;
                        let has_shared = m.shared > 0 && routed_end < inter;
                        let row_bytes = if q.is_q4() {
                            4 + q.cols.div_ceil(latent0_kernel::Q4_GROUP_SIZE) * 2
                                + latent0_kernel::q4::q4_row_packed_bytes(q.cols)
                        } else if q.row_frac.is_some() {
                            q.cols * 2 + 4
                        } else {
                            q.cols * 4
                        };
                        // 1 expert = gate [ei x H] + up [ei x H] + down [H x ei] ≈ 3 * ei * row_bytes
                        let bytes_per_expert = (3 * ei * row_bytes).max(1);
                        let exp_target = k.min(16 << 20);
                        let raw_per = (exp_target / bytes_per_expert).max(1).min(e_cnt);
                        // Round down to a clean power of 2 so `e_cnt` (e.g. 64/128) partitions cleanly.
                        let per_shard = (1usize << raw_per.ilog2()).min(e_cnt).max(1);
                        let mut routed_groups = Vec::with_capacity(e_cnt.div_ceil(per_shard));
                        let mut e0 = 0usize;
                        while e0 < e_cnt {
                            let e1 = (e0 + per_shard).min(e_cnt);
                            let g_part = part(&name, q, [e0 * ei, e1 * ei], full.1)?;
                            let u_part = part(&name, q, [inter + e0 * ei, inter + e1 * ei], full.1)?;
                            routed_groups.push((e0, e1, g_part, u_part));
                            e0 = e1;
                        }
                        let shared = if has_shared {
                            Some((
                                part(&name, q, [routed_end, inter], full.1)?,
                                part(&name, q, [inter + routed_end, 2 * inter], full.1)?,
                            ))
                        } else {
                            None
                        };
                        pending_moe_gu = Some(PendingMoeGu {
                            layer,
                            per_shard,
                            routed_groups,
                            shared,
                        });
                        continue;
                    }
                    if is_moe_layer && index == 3 {
                        if let Some(pm) = pending_moe_gu.take() {
                            ensure!(pm.layer == layer, "mismatched MoE gu/down layer order");
                            let m = moe_cfg.unwrap();
                            let ei = m.expert_inter as usize;
                            let routed_end = m.experts as usize * ei;
                            let inter = q.cols;
                            if let Some((sg, su)) = pm.shared {
                                let sd = part(&name, q, full.0, [routed_end, inter])?;
                                write_shard(
                                    format!("layers.{layer}.expert.shared"),
                                    vec![sg, su, sd],
                                    &mut shards,
                                )?;
                            }
                            let _ = pm.per_shard;
                            for (e0, e1, gp, up) in pm.routed_groups {
                                let dp = part(&name, q, full.0, [e0 * ei, e1 * ei])?;
                                write_shard(
                                    format!("layers.{layer}.experts[{e0}..{e1}]"),
                                    vec![gp, up, dp],
                                    &mut shards,
                                )?;
                            }
                            continue;
                        }
                    }
                    let row_bytes = if q.is_q4() {
                        4 + q.cols.div_ceil(latent0_kernel::Q4_GROUP_SIZE) * 2
                            + latent0_kernel::q4::q4_row_packed_bytes(q.cols)
                    } else if q.row_frac.is_some() {
                        q.cols * 2 + 4
                    } else {
                        q.cols * 4
                    };
                    let per = (k / row_bytes).max(1);
                    let mut r0 = 0;
                    while r0 < q.rows {
                        let r1 = (r0 + per).min(q.rows);
                        let nb = (r1 - r0) * row_bytes;
                        if open_bytes > 0
                            && (open_bytes + nb > k || open[0].dtype != q.dtype_str())
                        {
                            flush_open(&mut open, &mut open_bytes, &mut shards, &mut write_shard)?;
                        }
                        open.push(part(&name, q, [r0, r1], full.1)?);
                        open_bytes += nb;
                        r0 = r1;
                    }
                }
                "layer" => layer_regions.push(part(&name, q, full.0, full.1)?),
                "op" => {
                    for (op, r) in op_parts(index, layer, nl, q, &architecture) {
                        write_shard(op, vec![part(&name, q, r, full.1)?], &mut shards)?;
                    }
                }
                "rows" => {
                    let kk = k.min(q.rows);
                    for b in 0..kk {
                        let r = [b * q.rows / kk, (b + 1) * q.rows / kk];
                        write_shard(
                            format!("{name}.rows[{}..{}]", r[0], r[1]),
                            vec![part(&name, q, r, full.1)?],
                            &mut shards,
                        )?;
                    }
                }
                _ => {
                    if q.is_q4() {
                        let ng = q.cols.div_ceil(latent0_kernel::Q4_GROUP_SIZE);
                        let kk = k.min(ng);
                        for b in 0..kk {
                            let c0 = (b * ng / kk) * latent0_kernel::Q4_GROUP_SIZE;
                            let c1 = (((b + 1) * ng / kk) * latent0_kernel::Q4_GROUP_SIZE).min(q.cols);
                            if c0 < c1 {
                                write_shard(
                                    format!("{name}.cols[{c0}..{c1}]"),
                                    vec![part(&name, q, full.0, [c0, c1])?],
                                    &mut shards,
                                )?;
                            }
                        }
                    } else {
                        let kk = k.min(q.cols);
                        for b in 0..kk {
                            let c = [b * q.cols / kk, (b + 1) * q.cols / kk];
                            write_shard(
                                format!("{name}.cols[{}..{}]", c[0], c[1]),
                                vec![part(&name, q, full.0, c)?],
                                &mut shards,
                            )?;
                        }
                    }
                }
            }
        }
        if kind == "max" && layer == nl && !open.is_empty() {
            let regs = std::mem::take(&mut open);
            write_shard(pack_name(&regs), regs, &mut shards)?;
        }
        Ok(())
    })?;
    if kind == "layer" {
        flush_layer(regions_layer, &mut layer_regions, &mut shards, &mut write_shard)?;
    }
    let is_q4 = tensors.iter().any(|t| t.dtype == "q4_g32");
    let plan = execution_plan(nl, fused);
    let pk = sk.verifying_key();
    let body = ManifestBody {
        schema: MANIFEST_SCHEMA.into(),
        model: ModelInfo {
            id: model_id.into(),
            revision,
            source_files,
        },
        architecture,
        kernel: KernelInfo {
            protocol: PROTOCOL.into(),
            kernel: KERNEL.into(),
            field_modulus: "2^61-1".into(),
            weight_format: if i32w {
                "i32-global-pow2"
            } else if is_q4 {
                "q4-g32-pow2"
            } else {
                "i16-per-row-pow2"
            }
            .into(),
            fused_rounds: fused,
            wbits: if is_q4 { 15 } else { wbits() as i64 },
            granularity: gran.clone(),
            norms_folded: !is_q4,
        },
        execution_plan_digest: plan_digest(&plan)?,
        execution_plan: plan,
        tensors,
        shards,
        signing: SigningInfo {
            algorithm: "ed25519".into(),
            key_id: key_id(&pk),
        },
    };
    let signed = sign_manifest(body, sk)?;
    verify_manifest(&signed, &pk)?;
    atomic_write(
        &store.dir.join("coordinator.pub"),
        hex(pk.as_bytes()).as_bytes(),
    )?;
    atomic_write(
        &store.manifest_path(&signed.model_digest)?,
        &serde_json::to_vec(&signed)?,
    )?;
    let al = alias_fmt(model_id, fused, i32w, is_q4);
    let mut aliases = store.aliases();
    aliases.insert(al.clone(), signed.model_digest.clone());
    atomic_write(
        &store.dir.join("aliases.json"),
        &serde_json::to_vec_pretty(&aliases)?,
    )?;
    Ok(RegisterReport {
        model_digest: signed.model_digest.clone(),
        alias: al,
        tensors: signed.body.tensors.len(),
        shards: signed.body.shards.len(),
        kernel_bytes,
        new_shard_bytes: new_bytes,
        prepare_s: t0.elapsed().as_secs_f64(),
        source_hash_s,
    })
}

// ------------------------------------------------------------------ reading kernel matrices back

/// Shards needed for the piece `[start, end)` (end = nl+1 includes the LM head), exactly
/// the tensors `stream_quantized_opts` would deliver for that piece.
pub fn piece_tensors(v: &Verified, range: (usize, usize)) -> Vec<String> {
    let b = &v.m.body;
    let nl = b.architecture.num_layers as usize;
    let fused = b.kernel.fused_rounds;
    let (ra, rb) = range;
    let lend = rb.min(nl);
    let mut out: Vec<String> = b
        .tensors
        .iter()
        .filter(|t| (t.layer as usize) >= ra && (t.layer as usize) < lend)
        .map(|t| t.name.clone())
        .collect();
    if fused && lend < nl && ra < lend {
        out.push(tensor_name(lend, 0, nl));
    }
    if rb == nl + 1 {
        out.push("lm_head".into());
    }
    out
}

pub fn shards_for_tensors(v: &Verified, tensors: &[String]) -> Vec<String> {
    let set: std::collections::HashSet<&String> = tensors.iter().collect();
    let mut out: Vec<String> =
        v.m.body
            .shards
            .iter()
            .filter(|s| s.regions.iter().any(|r| set.contains(&r.tensor)))
            .map(|s| s.shard_digest.clone())
            .collect();
    out.dedup();
    out
}

/// Assemble kernel matrices from verified shard payloads. `payload(digest)` must return
/// bytes whose SHA-256 the caller has checked against the manifest; here we re-check the
/// region tiling, scales consistency and the full-tensor digest.
pub fn assemble(
    v: &Verified,
    tensors: &[String],
    payload: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<HashMap<String, QMatrix>> {
    let mut checks = Vec::new();
    let out = assemble_with(v, tensors, payload, &mut checks)?;
    finish_digest_checks(checks)?;
    Ok(out)
}

/// A full-tensor digest check running on its own thread (no copy of the tensor: it hashes the
/// assembled bytes the matrix itself borrows).
pub struct DigestCheck(std::thread::JoinHandle<Result<()>>);

/// Wait for digest checks; the first failure is the error.
pub fn finish_digest_checks(checks: Vec<DigestCheck>) -> Result<()> {
    let mut first = Ok(());
    for c in checks {
        let r = c.0.join().map_err(|_| anyhow::anyhow!("tensor digest check panicked")).and_then(|r| r);
        if first.is_ok() {
            first = r;
        }
    }
    first
}

/// SHA-256 of a tensor's canonical bytes (`region_bytes` of the whole tensor) from its parts:
/// the row scales (i16 tensors) then the row-major little-endian weights.
fn tensor_digest_parts(rf: &[i32], w: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for f in rf {
        h.update(f.to_le_bytes());
    }
    for c in w.chunks(1 << 20) {
        h.update(c);
    }
    format!("sha256:{}", hex(&h.finalize()))
}

fn tensor_digest_q4_parts(rf: &[i32], scales: &[u16], packed: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for f in rf {
        h.update(f.to_le_bytes());
    }
    let mut sb = Vec::with_capacity(4096);
    for chunk in scales.chunks(2048) {
        sb.clear();
        for &m in chunk {
            sb.extend_from_slice(&m.to_le_bytes());
        }
        h.update(&sb);
    }
    for c in packed.chunks(1 << 20) {
        h.update(c);
    }
    format!("sha256:{}", hex(&h.finalize()))
}

/// [`assemble`] with the full-tensor digest checks started on background threads (pushed to
/// `checks`) instead of awaited. The weights are not copied: each matrix borrows the assembled
/// bytes (`W16::Shared`). Callers must await `checks` ([`finish_digest_checks`]) and discard
/// everything derived from these matrices if a check fails.
pub fn assemble_with(
    v: &Verified,
    tensors: &[String],
    mut payload: impl FnMut(&str) -> Result<Vec<u8>>,
    checks: &mut Vec<DigestCheck>,
) -> Result<HashMap<String, QMatrix>> {
    let b = &v.m.body;
    let want: std::collections::HashSet<&String> = tensors.iter().collect();
    struct Acc {
        w: Vec<u8>,
        q4_scales: Vec<u16>,
        rf: Vec<Option<i32>>,
        covered: u64,
    }
    let mut acc: HashMap<String, Acc> = HashMap::new();
    // fetch this group's shards, then check every payload against the signed manifest in
    // parallel (SHA-256 is the dominant cost of streaming a large kernel; one core does
    // ~170 MB/s here)
    let needed: Vec<_> = b.shards.iter().filter(|s| s.regions.iter().any(|r| want.contains(&r.tensor))).collect();
    let payloads: Vec<Vec<u8>> = needed.iter().map(|s| payload(&s.shard_digest)).collect::<Result<_>>()?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(payloads.len().max(1));
    let ok: Vec<bool> = std::thread::scope(|sc| {
        let per = payloads.len().div_ceil(threads.max(1)).max(1);
        let hs: Vec<_> = payloads
            .chunks(per)
            .zip(needed.chunks(per))
            .map(|(ps, ss)| sc.spawn(move || ps.iter().zip(ss).map(|(p, s)| p.len() as u64 == s.payload_bytes && crate::verify_payload(&s.payload_digest, p)).collect::<Vec<_>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    ensure!(ok.len() == needed.len(), "shard verification did not complete");
    for ((s, bytes), ok) in needed.iter().zip(payloads).zip(ok) {
        ensure!(ok, "shard {} payload does not match the signed manifest", s.operation);
        let mut pos = 0usize;
        for r in &s.regions {
            let t = &b.tensors[*v
                .tensor_ix
                .get(&r.tensor)
                .context("region names an unknown tensor")?];
            let (r0, r1, c0, c1) = (
                r.rows[0] as usize,
                r.rows[1] as usize,
                r.cols[0] as usize,
                r.cols[1] as usize,
            );
            ensure!(
                r0 < r1 && r1 <= t.rows as usize && c0 < c1 && c1 <= t.cols as usize,
                "region out of bounds"
            );
            if t.dtype == "q4_g32" {
                ensure!(
                    c0 % latent0_kernel::Q4_GROUP_SIZE == 0,
                    "q4_g32 region col start ({c0}) not aligned to {}",
                    latent0_kernel::Q4_GROUP_SIZE
                );
                let t_cols = t.cols as usize;
                let t_ng = t_cols.div_ceil(latent0_kernel::Q4_GROUP_SIZE);
                let t_rb = latent0_kernel::q4::q4_row_packed_bytes(t_cols);
                let a = acc.entry(r.tensor.clone()).or_insert_with(|| Acc {
                    w: vec![0u8; t.rows as usize * t_rb],
                    q4_scales: vec![0u16; t.rows as usize * t_ng],
                    rf: vec![None; t.rows as usize],
                    covered: 0,
                });
                for row in r0..r1 {
                    let f = i32::from_le_bytes(bytes[pos..pos + 4].try_into()?);
                    pos += 4;
                    ensure!(
                        a.rf[row].is_none_or(|x| x == f),
                        "inconsistent row scales across shards"
                    );
                    a.rf[row] = Some(f);
                }
                let g0 = c0 / latent0_kernel::Q4_GROUP_SIZE;
                let ng = (c1 - c0).div_ceil(latent0_kernel::Q4_GROUP_SIZE);
                for row in r0..r1 {
                    for g in 0..ng {
                        let m = u16::from_le_bytes(bytes[pos..pos + 2].try_into()?);
                        ensure!(m <= latent0_kernel::Q4_MAX_SCALE, "q4_g32 scale exceeds max");
                        pos += 2;
                        a.q4_scales[row * t_ng + g0 + g] = m;
                    }
                }
                let nc = c1 - c0;
                let reg_rb = latent0_kernel::q4::q4_row_packed_bytes(nc);
                let byte_c0 = c0 / 2;
                for row in r0..r1 {
                    let dst = row * t_rb + byte_c0;
                    a.w[dst..dst + reg_rb].copy_from_slice(&bytes[pos..pos + reg_rb]);
                    pos += reg_rb;
                }
                a.covered += ((r1 - r0) * nc) as u64;
                continue;
            }
            ensure!(
                t.dtype == "i16" || t.dtype == "i32",
                "unsupported tensor dtype {}",
                t.dtype
            );
            let es = if t.dtype == "i16" { 2 } else { 4 };
            let per_row = t.dtype == "i16";
            let a = acc.entry(r.tensor.clone()).or_insert_with(|| Acc {
                w: vec![0u8; (t.rows * t.cols) as usize * es],
                q4_scales: Vec::new(),
                rf: vec![None; t.rows as usize],
                covered: 0,
            });
            if per_row {
                for row in r0..r1 {
                    let f = i32::from_le_bytes(bytes[pos..pos + 4].try_into()?);
                    pos += 4;
                    ensure!(
                        a.rf[row].is_none_or(|x| x == f),
                        "inconsistent row scales across shards"
                    );
                    a.rf[row] = Some(f);
                }
            }
            for row in r0..r1 {
                let n = (c1 - c0) * es;
                let dst = (row * t.cols as usize + c0) * es;
                a.w[dst..dst + n].copy_from_slice(&bytes[pos..pos + n]);
                pos += n;
            }
            a.covered += ((r1 - r0) * (c1 - c0)) as u64;
        }
        ensure!(
            pos == bytes.len(),
            "shard {} has trailing bytes",
            s.operation
        );
    }
    let mut out = HashMap::new();
    for name in tensors {
        let t = &b.tensors[*v
            .tensor_ix
            .get(name)
            .with_context(|| format!("manifest has no tensor {name}"))?];
        let a = acc
            .remove(name)
            .with_context(|| format!("no shard covers tensor {name}"))?;
        ensure!(
            a.covered == t.rows * t.cols,
            "shards do not tile tensor {name} exactly"
        );
        let (rows, cols) = (t.rows as usize, t.cols as usize);
        let q = if t.dtype == "q4_g32" {
            let rf: Vec<i32> =
                a.rf.iter()
                    .map(|x| x.context("missing row scale"))
                    .collect::<Result<_>>()?;
            let (hrf, hsc, hpk, want, nm) = (rf.clone(), a.q4_scales.clone(), a.w.clone(), t.tensor_digest.clone(), name.clone());
            checks.push(DigestCheck(std::thread::spawn(move || {
                ensure!(
                    tensor_digest_q4_parts(&hrf, &hsc, &hpk) == want,
                    "assembled q4 tensor {nm} does not match its digest"
                );
                Ok(())
            })));
            let q4m = latent0_kernel::Q4Matrix::from_row_major_parts(rows, cols, a.q4_scales, a.w)?;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16: Default::default(),
                q4: Some(q4m),
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|d| d as i32),
                accel: Default::default(),
            }
        } else if t.dtype == "i16" {
            let rf: Vec<i32> =
                a.rf.iter()
                    .map(|x| x.context("missing row scale"))
                    .collect::<Result<_>>()?;
            // the weights borrow the assembled bytes (no i16 copy); the digest thread hashes
            // the same bytes
            let bytes: std::sync::Arc<Vec<u8>> = std::sync::Arc::new(a.w);
            let (hb, hrf, want, nm) = (bytes.clone(), rf.clone(), t.tensor_digest.clone(), name.clone());
            checks.push(DigestCheck(std::thread::spawn(move || {
                ensure!(tensor_digest_parts(&hrf, &hb) == want, "assembled tensor {nm} does not match its digest");
                Ok(())
            })));
            let n = bytes.len() / 2;
            // SAFETY: the Vec is immutable once shared and kept alive by the Arc
            let w16 = unsafe { latent0_kernel::W16::shared(bytes, 0, n)? };
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16,
                q4: None,
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|d| d as i32),
                accel: Default::default(),
            }
        } else {
            let w =
                a.w.chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w,
                w16: Default::default(),
                q4: None,
                row_frac: None,
                align_delta: None,
                accel: Default::default(),
            }
        };
        if q.row_frac.is_none() {
            ensure!(
                digest_str(&region_bytes(&q, [0, rows], [0, cols])) == t.tensor_digest,
                "assembled tensor {name} does not match its digest"
            );
        }
        out.insert(name.clone(), q);
    }
    Ok(out)
}

/// Stream the kernel matrices of a piece, in the exact order and shape of
/// [`crate::ss::stream_quantized_opts`], from verified registry shards.
pub fn stream_kernel(
    v: &Verified,
    range: Option<(usize, usize)>,
    mut payload: impl FnMut(&str) -> Result<Vec<u8>>,
    mut f: impl FnMut(usize, Vec<QMatrix>) -> Result<()>,
) -> Result<()> {
    // Full-tensor digest checks run on background threads while the next layer is read and
    // assembled (one core does ~250 MB/s of SHA-256 without SHA instructions: the checks were
    // 90% of streaming a kernel). `f` may therefore see a matrix before its check completed:
    // every caller derives only local state and discards it when this returns Err.
    let mut checks: Vec<DigestCheck> = Vec::new();
    let max_pending = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2) * 2;
    let r = stream_kernel_inner(v, range, &mut payload, &mut f, &mut checks, max_pending);
    let c = finish_digest_checks(checks);
    r.and(c)
}

fn stream_kernel_inner(
    v: &Verified,
    range: Option<(usize, usize)>,
    payload: &mut impl FnMut(&str) -> Result<Vec<u8>>,
    f: &mut impl FnMut(usize, Vec<QMatrix>) -> Result<()>,
    checks: &mut Vec<DigestCheck>,
    max_pending: usize,
) -> Result<()> {
    // bound the bytes waiting for a check: await the oldest checks first
    let bound = |checks: &mut Vec<DigestCheck>| -> Result<()> {
        if checks.len() > max_pending {
            let rest = checks.split_off(checks.len() - max_pending);
            finish_digest_checks(std::mem::replace(checks, rest))?;
        }
        Ok(())
    };
    let b = &v.m.body;
    let nl = b.architecture.num_layers as usize;
    set_wbits_for_cols(
        (b.architecture
            .hidden_size
            .max(b.architecture.intermediate_size)) as usize,
    );
    let (ra, rb) = range.unwrap_or((0, nl + 1));
    ensure!(ra < rb && rb <= nl + 1, "bad piece");
    let lend = rb.min(nl);
    for layer in ra..lend {
        let names: Vec<String> = b
            .tensors
            .iter()
            .filter(|t| t.layer as usize == layer && layer < nl)
            .map(|t| t.name.clone())
            .collect();
        let mut m = assemble_with(v, &names, &mut *payload, checks)?;
        bound(checks)?;
        let mut idx: Vec<(usize, String)> = names
            .iter()
            .map(|n| (b.tensors[v.tensor_ix[n]].index as usize, n.clone()))
            .collect();
        idx.sort();
        f(
            layer,
            idx.into_iter()
                .map(|(_, n)| m.remove(&n).unwrap())
                .collect(),
        )?;
    }
    if b.kernel.fused_rounds && lend < nl && ra < lend {
        let n = tensor_name(lend, 0, nl);
        let mut m = assemble_with(v, std::slice::from_ref(&n), &mut *payload, checks)?;
        f(lend, vec![m.remove(&n).unwrap()])?;
    }
    if rb == nl + 1 {
        let mut m = assemble_with(v, &["lm_head".to_string()], &mut *payload, checks)?;
        f(nl, vec![m.remove("lm_head").unwrap()])?;
    }
    Ok(())
}

/// A registry shard's bytes, length-checked only: for callers that pass them to [`assemble`] /
/// [`stream_kernel`], which check every payload against the signed manifest (hashing once
/// instead of twice).
pub fn read_store_payload_unhashed(store: &Store, v: &Verified, d: &str) -> Result<Vec<u8>> {
    let s = &v.m.body.shards[*v.shard_ix.get(d).context("unknown shard")?];
    let h = hex(&parse_digest(d)?);
    let p_origin = store.origin.join("shards").join(&h);
    let path = if p_origin.is_file() {
        p_origin
    } else {
        store.cdn.join("shards").join(&h)
    };
    let b = std::fs::read(&path)
        .with_context(|| format!("registry is missing shard {} ({d})", s.operation))?;
    ensure!(b.len() as u64 == s.payload_bytes, "registry shard {} has the wrong length", s.operation);
    Ok(b)
}

pub fn read_store_payload(store: &Store, v: &Verified, d: &str) -> Result<Vec<u8>> {
    let s = &v.m.body.shards[*v.shard_ix.get(d).context("unknown shard")?];
    let h = hex(&parse_digest(d)?);
    let p_origin = store.origin.join("shards").join(&h);
    let path = if p_origin.is_file() {
        p_origin
    } else {
        store.cdn.join("shards").join(&h)
    };
    let b = std::fs::read(&path)
        .with_context(|| format!("registry is missing shard {} ({d})", s.operation))?;
    ensure!(
        crate::verify_payload(&s.payload_digest, &b),
        "registry shard {} is corrupt",
        s.operation
    );
    Ok(b)
}
