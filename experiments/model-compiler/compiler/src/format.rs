//! §10 Latent Executable Format (`.latent`).
//!
//! Compact, versioned, integrity-verified binary package format supporting heterogeneous
//! compiled weight representations per matrix (packed Q4_0, exact AVX2 bitplanes, T-MAC i8
//! bitplanes, low-rank Q4 factors, entropy-coded Q4) plus embedded model config, tokenizer,
//! execution graph, memory allocation plan, and SHA-256 package digest.
//!
//! Binary layout:
//!   [8 bytes]   Magic: b"LATENT01"
//!   [4 bytes]   Version: u32 (1)
//!   [4 bytes]   Manifest JSON length (u32 LE)
//!   [N bytes]   Manifest JSON (architecture, hardware reqs, memory plan, tensor table, digests)
//!   [4 bytes]   Tokenizer JSON length (u32 LE)
//!   [T bytes]   Tokenizer JSON bytes
//!   [Payload]   Concatenated aligned compiled tensor sections (referenced by offset+len in manifest)
//!   [32 bytes]  Trailing SHA-256 over all preceding bytes
//!
//! Self-contained native executable bundling (§11):
//!   Appending `[.latent bytes][u64 LE payload_len][8-byte trailer magic b"L0BUNDLE"]` onto a
//!   compiled `latent-run` binary produces a single zero-dependency executable `./compiled-model`
//!   that mmap/reads its own embedded `.latent` payload!

use crate::exp_c_bitplane::BitplaneMatrix;
use crate::exp_d_factor::LowRankQ4;
use crate::exp_e_superopt::BackendKind;
use crate::gptq::{BitplaneGrid, CalibBitplaneMatrix};
use crate::quant_ext::MatrixQ8;
use crate::weights::{MatrixQ4, hex_digest};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const LATENT_MAGIC: &[u8; 8] = b"LATENT01";
pub const BUNDLE_TRAILER_MAGIC: &[u8; 8] = b"L0BUNDLE";
pub const FORMAT_VERSION: u32 = 2;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelArchMeta {
    pub model_id: String,
    pub source_sha256: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareReqs {
    pub arch: String,
    pub required_features: Vec<String>,
    pub compile_profile: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub total_weight_bytes: usize,
    pub kv_cache_bytes_per_token: usize,
    pub max_scratch_bytes: usize,
    pub estimated_peak_rss_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub kind: TensorPayloadKind,
    pub rows: usize,
    pub cols: usize,
    pub extra: usize, // e.g. bits (2/3/4) or rank for LowRank
    pub offset: u64,
    pub len: u64,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorPayloadKind {
    F32Vec,
    F16Matrix,
    Q4Interleaved,
    Q8_0,
    BitplaneExact,
    BitplaneTmac,
    CalibBitplane,
    LowRankQ4,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatentManifest {
    pub format_version: u32,
    pub arch: ModelArchMeta,
    pub hardware: HardwareReqs,
    pub memory_plan: MemoryPlan,
    pub backend_counts: std::collections::BTreeMap<String, usize>,
    pub tensors: Vec<TensorEntry>,
    /// Optional Tied-Head QuaRot orthogonal rotation seed (`R` after embed, `R^T` before final_norm).
    #[serde(default)]
    pub residual_rot_seed: Option<u64>,
}

/// Builder that serializes compiled tensors into a `.latent` package.
pub struct LatentPackageWriter {
    pub arch: ModelArchMeta,
    pub hardware: HardwareReqs,
    pub tokenizer_json: Vec<u8>,
    pub tensors: Vec<TensorEntry>,
    pub payload: Vec<u8>,
    pub max_scratch: usize,
    pub backend_counts: std::collections::BTreeMap<String, usize>,
    pub residual_rot_seed: Option<u64>,
}

impl LatentPackageWriter {
    pub fn new(arch: ModelArchMeta, hardware: HardwareReqs, tokenizer_json: Vec<u8>) -> Self {
        Self {
            arch,
            hardware,
            tokenizer_json,
            tensors: Vec::new(),
            payload: Vec::new(),
            max_scratch: 0,
            backend_counts: std::collections::BTreeMap::new(),
            residual_rot_seed: None,
        }
    }

    fn append_blob(
        &mut self,
        name: &str,
        kind: TensorPayloadKind,
        rows: usize,
        cols: usize,
        extra: usize,
        bytes: &[u8],
        label: &str,
    ) {
        // Align each section to 64 bytes (cache line)
        while self.payload.len() % 64 != 0 {
            self.payload.push(0);
        }
        let offset = self.payload.len() as u64;
        self.payload.extend_from_slice(bytes);
        let mut h = Sha256::new();
        h.update(bytes);
        let sha256 = hex_digest(h.finalize());
        self.tensors.push(TensorEntry {
            name: name.to_string(),
            kind,
            rows,
            cols,
            extra,
            offset,
            len: bytes.len() as u64,
            sha256,
        });
        *self.backend_counts.entry(label.to_string()).or_insert(0) += 1;
    }

    pub fn add_f32_vec(&mut self, name: &str, v: &[f32]) {
        let bytes: &[u8] = bytemuck::cast_slice(v);
        self.append_blob(name, TensorPayloadKind::F32Vec, 1, v.len(), 0, bytes, "f32_vec");
    }

    pub fn add_f16_matrix(&mut self, name: &str, rows: usize, cols: usize, data_f32: &[f32]) {
        let mut raw = Vec::with_capacity(data_f32.len() * 2);
        for &v in data_f32 {
            raw.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        self.append_blob(name, TensorPayloadKind::F16Matrix, rows, cols, 16, &raw, "f16_embed");
    }

    pub fn add_q4(&mut self, name: &str, q4: &MatrixQ4) {
        let mut raw = Vec::with_capacity(q4.packed_bytes());
        for rb in 0..(q4.rows * q4.n_blocks) {
            raw.extend_from_slice(&q4.scales[rb].to_le_bytes());
            raw.extend_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
        }
        self.max_scratch = self.max_scratch.max(q4.cols + q4.n_blocks * 4);
        self.append_blob(
            name,
            TensorPayloadKind::Q4Interleaved,
            q4.rows,
            q4.cols,
            4,
            &raw,
            BackendKind::Q4Avx2.name(),
        );
    }

    pub fn add_q8(&mut self, name: &str, q8: &MatrixQ8) {
        self.max_scratch = self.max_scratch.max(q8.cols + q8.n_blocks * 4);
        self.append_blob(
            name,
            TensorPayloadKind::Q8_0,
            q8.rows,
            q8.cols,
            8,
            &q8.data,
            "q8_0_avx2",
        );
    }

    pub fn add_calib_bitplane(&mut self, name: &str, cb: &CalibBitplaneMatrix) {
        let bp = &cb.bp;
        let grid_flag: u8 = match cb.grid {
            BitplaneGrid::TwosComplement => 0,
            BitplaneGrid::BalancedOdd => 1,
        };
        let mut raw = Vec::with_capacity(8 + cb.total_bytes());
        raw.push(bp.bits as u8);
        raw.push(grid_flag);
        raw.extend_from_slice(&[0u8; 2]);
        let sp_nnz = cb.sparse.as_ref().map(|s| s.nnz() as u32).unwrap_or(0);
        raw.extend_from_slice(&sp_nnz.to_le_bytes());
        for s in &bp.tiled_scales {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        raw.extend_from_slice(&bp.tiled_planes);
        if let Some(ref sp) = cb.sparse {
            for &rp in &sp.row_ptr {
                raw.extend_from_slice(&rp.to_le_bytes());
            }
            for &ci in &sp.col_idx {
                raw.extend_from_slice(&ci.to_le_bytes());
            }
            for &v in &sp.vals_f16 {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let label = match (bp.bits, cb.grid) {
            (4, BitplaneGrid::TwosComplement) => "calib_bp4_gptq_exact",
            (3, BitplaneGrid::BalancedOdd) => "calib_bp3_bal_gptq",
            (2, BitplaneGrid::BalancedOdd) => "calib_bp2_bal_gptq",
            _ => "calib_bp_custom",
        };
        let scratch = bp.n_blocks * (8 * 32 + 4);
        self.max_scratch = self.max_scratch.max(scratch);
        self.append_blob(
            name,
            TensorPayloadKind::CalibBitplane,
            bp.rows,
            bp.cols,
            bp.bits,
            &raw,
            label,
        );
    }

    pub fn add_bitplane(&mut self, name: &str, bp: &BitplaneMatrix, exact: bool) {
        let mut raw = Vec::with_capacity(bp.total_bytes());
        for s in &bp.tiled_scales {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        raw.extend_from_slice(&bp.tiled_planes);
        let scratch = bp.n_blocks * (8 * if exact { 32 } else { 16 } + 4);
        self.max_scratch = self.max_scratch.max(scratch);
        let (kind, label) = if exact {
            (TensorPayloadKind::BitplaneExact, BackendKind::Bitplane4ExactAvx2.name())
        } else if bp.bits == 3 {
            (TensorPayloadKind::BitplaneTmac, BackendKind::Bitplane3TmacI8Avx2.name())
        } else {
            (TensorPayloadKind::BitplaneTmac, BackendKind::Bitplane4TmacI8Avx2.name())
        };
        self.append_blob(name, kind, bp.rows, bp.cols, bp.bits, &raw, label);
    }

    pub fn add_lowrank_q4(&mut self, name: &str, lr: &LowRankQ4) {
        let mut raw = Vec::with_capacity(8 + lr.total_bytes());
        let a_len = lr.a_q4.packed_bytes() as u32;
        let b_len = lr.b_q4.packed_bytes() as u32;
        raw.extend_from_slice(&a_len.to_le_bytes());
        raw.extend_from_slice(&b_len.to_le_bytes());
        for rb in 0..(lr.a_q4.rows * lr.a_q4.n_blocks) {
            raw.extend_from_slice(&lr.a_q4.scales[rb].to_le_bytes());
            raw.extend_from_slice(&lr.a_q4.qs[rb * 16..(rb + 1) * 16]);
        }
        for rb in 0..(lr.b_q4.rows * lr.b_q4.n_blocks) {
            raw.extend_from_slice(&lr.b_q4.scales[rb].to_le_bytes());
            raw.extend_from_slice(&lr.b_q4.qs[rb * 16..(rb + 1) * 16]);
        }
        self.max_scratch = self.max_scratch.max(lr.rank * 4 + lr.cols);
        self.append_blob(
            name,
            TensorPayloadKind::LowRankQ4,
            lr.rows,
            lr.cols,
            lr.rank,
            &raw,
            BackendKind::LowRankQ4.name(),
        );
    }

    pub fn write_to_file(self, path: &Path) -> Result<(LatentManifest, String, usize)> {
        let head_dim = self.arch.hidden_size / self.arch.num_attention_heads;
        let kv_per_tok = self.arch.num_hidden_layers * 2 * self.arch.num_key_value_heads * head_dim * 4;
        let total_weight_bytes = self.payload.len();
        let memory_plan = MemoryPlan {
            total_weight_bytes,
            kv_cache_bytes_per_token: kv_per_tok,
            max_scratch_bytes: self.max_scratch,
            estimated_peak_rss_bytes: total_weight_bytes + kv_per_tok * 512 + self.max_scratch + 16 * 1024 * 1024,
        };
        let manifest = LatentManifest {
            format_version: FORMAT_VERSION,
            arch: self.arch,
            hardware: self.hardware,
            memory_plan,
            backend_counts: self.backend_counts,
            tensors: self.tensors,
            residual_rot_seed: self.residual_rot_seed,
        };
        let man_bytes = serde_json::to_vec(&manifest)?;

        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut f = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut h = Sha256::new();

        let mut write_hashed = |buf: &[u8]| -> Result<()> {
            f.write_all(buf)?;
            h.update(buf);
            Ok(())
        };

        write_hashed(LATENT_MAGIC)?;
        write_hashed(&FORMAT_VERSION.to_le_bytes())?;
        write_hashed(&(man_bytes.len() as u32).to_le_bytes())?;
        write_hashed(&man_bytes)?;
        write_hashed(&(self.tokenizer_json.len() as u32).to_le_bytes())?;
        write_hashed(&self.tokenizer_json)?;
        write_hashed(&self.payload)?;

        let digest = h.finalize();
        f.write_all(&digest)?;
        let total_size = f.metadata()?.len() as usize;
        Ok((manifest, hex_digest(digest), total_size))
    }
}

/// Loaded `.latent` package verified by SHA-256.
pub struct LatentPackage {
    pub manifest: LatentManifest,
    pub tokenizer_json: Vec<u8>,
    pub payload: Vec<u8>,
    pub file_sha256: String,
    pub package_bytes: usize,
}

impl LatentPackage {
    pub fn load_file(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(&data)
    }

    /// Check if the currently running executable has a bundled `.latent` payload appended!
    pub fn load_embedded_from_exe(exe_path: &Path) -> Result<Option<(Self, usize)>> {
        let mut f = File::open(exe_path)?;
        let total_len = f.metadata()?.len();
        if total_len < 16 {
            return Ok(None);
        }
        f.seek(SeekFrom::End(-16))?;
        let mut trailer = [0u8; 16];
        f.read_exact(&mut trailer)?;
        if &trailer[8..16] != BUNDLE_TRAILER_MAGIC {
            return Ok(None);
        }
        let payload_len = u64::from_le_bytes(trailer[0..8].try_into().unwrap());
        ensure!(payload_len + 16 <= total_len, "corrupt L0BUNDLE trailer");
        let code_len = (total_len - payload_len - 16) as usize;
        f.seek(SeekFrom::Start(code_len as u64))?;
        let mut buf = vec![0u8; payload_len as usize];
        f.read_exact(&mut buf)?;
        Ok(Some((Self::from_bytes(&buf)?, code_len)))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        ensure!(data.len() >= 8 + 4 + 4 + 4 + 32, "truncated .latent file");
        ensure!(&data[0..8] == LATENT_MAGIC, "invalid .latent magic");
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        ensure!(version == 1 || version == FORMAT_VERSION, "unsupported .latent version {version}");

        let body = &data[..data.len() - 32];
        let expected_sig = &data[data.len() - 32..];
        let mut h = Sha256::new();
        h.update(body);
        let actual_sig = h.finalize();
        if actual_sig.as_slice() != expected_sig {
            bail!("SHA-256 package integrity check FAILED");
        }

        let mut pos = 12usize;
        let man_len = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let manifest: LatentManifest = serde_json::from_slice(&body[pos..pos + man_len])?;
        pos += man_len;

        let tok_len = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let tokenizer_json = body[pos..pos + tok_len].to_vec();
        pos += tok_len;

        let payload = body[pos..].to_vec();
        Ok(Self {
            manifest,
            tokenizer_json,
            payload,
            file_sha256: hex_digest(actual_sig),
            package_bytes: data.len(),
        })
    }

    pub fn tensor_slice(&self, entry: &TensorEntry) -> &[u8] {
        let s = entry.offset as usize;
        let e = s + entry.len as usize;
        &self.payload[s..e]
    }
}

/// Bundle a runtime binary + a `.latent` package into a single self-contained native executable!
pub fn bundle_standalone_executable(
    runtime_bin: &Path,
    latent_pkg: &Path,
    out_exe: &Path,
) -> Result<(usize, usize, usize)> {
    let bin_bytes = std::fs::read(runtime_bin)?;
    let pkg_bytes = std::fs::read(latent_pkg)?;
    if let Some(p) = out_exe.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = File::create(out_exe)?;
    f.write_all(&bin_bytes)?;
    f.write_all(&pkg_bytes)?;
    f.write_all(&(pkg_bytes.len() as u64).to_le_bytes())?;
    f.write_all(BUNDLE_TRAILER_MAGIC)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = f.metadata()?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(out_exe, perms)?;
    }
    let total = bin_bytes.len() + pkg_bytes.len() + 16;
    Ok((bin_bytes.len(), pkg_bytes.len(), total))
}
