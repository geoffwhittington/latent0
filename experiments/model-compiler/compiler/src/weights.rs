//! Real model weight loading (safetensors), canonical Q4_0 quantization,
//! Latent0 Q4Matrix conversion, and SHA-256 provenance tracking.

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use rand::SeedableRng;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::path::{Path, PathBuf};

pub const Q4_BLOCK: usize = 32;

/// Dense FP32 matrix in row-major `[rows, cols]` layout.
#[derive(Clone, Debug)]
pub struct MatrixF32 {
    pub name: String,
    pub model_id: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub sha256: String,
}

/// Canonical symmetric per-32-element Q4_0 quantized matrix (matches llama.cpp Q4_0 math).
///
/// For each row `r` and block `b` (32 columns):
///   `scale = max_k |w[r, 32*b + k]| / 7.0` (stored as IEEE f16)
///   `q[k] = round(w[r, 32*b + k] / scale).clamp(-8, 7)` (stored as `u = (q + 8) as u8` in 0..16)
/// Effective value: `w_hat = f16_to_f32(scale) * (u as i8 - 8) as f32`.
///
/// Storage layout (18 bytes per 32 weights = 4.5 bits/weight):
///   `scales`: `[rows * n_blocks]` of `f16` (2 bytes each)
///   `qs`:     `[rows * n_blocks * 16]` packed nibbles:
///             `qs[idx]` low nibble = weight `k`, high nibble = weight `k + 16`
///             (exact llama.cpp Q4_0 split-16 nibble layout for AVX2!).
#[derive(Clone, Debug)]
pub struct MatrixQ4 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    /// Interleaved llama.cpp-style blocks: each block is 18 bytes (2B f16 scale + 16B qs),
    /// OR split arrays for SIMD kernels. We keep canonical split arrays AND packed 4-row panels.
    pub scales: Vec<f16>,
    /// Packed nibbles `[rows * n_blocks * 16]`: byte `j in 0..16` has low=`q[j]+8`, high=`q[j+16]+8`.
    pub qs: Vec<u8>,
    /// Unpacked signed int8 weights `[-8..=7]` for analysis / compilation (not counted in runtime bytes).
    pub q_i8: Vec<i8>,
    pub sha256: String,
}

impl MatrixQ4 {
    /// Canonical packed Q4_0 byte size (exact llama.cpp Q4_0 size: 18 bytes per 32 weights).
    pub fn packed_bytes(&self) -> usize {
        self.rows * self.n_blocks * 18
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.packed_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }

    /// Dequantize entire matrix back to FP32 for error diagnostics.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..self.n_blocks {
                let s = self.scales[r * self.n_blocks + b].to_f32();
                let base_c = b * Q4_BLOCK;
                let base_q = (r * self.n_blocks + b) * 16;
                for j in 0..16 {
                    let byte = self.qs[base_q + j];
                    let lo = (byte & 0x0F) as i8 - 8;
                    let hi = (byte >> 4) as i8 - 8;
                    let c0 = base_c + j;
                    let c1 = base_c + j + 16;
                    if c0 < self.cols {
                        out[r * self.cols + c0] = s * lo as f32;
                    }
                    if c1 < self.cols {
                        out[r * self.cols + c1] = s * hi as f32;
                    }
                }
            }
        }
        out
    }

    /// Quantize an FP32 matrix to canonical Q4_0 (group size 32).
    pub fn quantize_f32(m: &MatrixF32) -> Self {
        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let mut scales = vec![f16::ZERO; rows * n_blocks];
        let mut qs = vec![0u8; rows * n_blocks * 16];
        let mut q_i8 = vec![0i8; rows * n_blocks * Q4_BLOCK];

        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for b in 0..n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let mut amax = 0.0f32;
                for &v in &row[c0..c1] {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let d_f32 = if amax == 0.0 { 0.0 } else { amax / 7.0 };
                let d_f16 = f16::from_f32(d_f32);
                let d = d_f16.to_f32();
                let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
                scales[r * n_blocks + b] = d_f16;

                let mut tmp = [0i8; 32];
                for k in 0..(c1 - c0) {
                    let q = (row[c0 + k] * inv_d).round().clamp(-8.0, 7.0) as i8;
                    tmp[k] = q;
                }
                let q_off = (r * n_blocks + b) * 32;
                q_i8[q_off..q_off + 32].copy_from_slice(&tmp);

                let p_off = (r * n_blocks + b) * 16;
                for j in 0..16 {
                    let lo = (tmp[j] + 8) as u8;
                    let hi = (tmp[j + 16] + 8) as u8;
                    qs[p_off + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }

        let mut hasher = Sha256::new();
        for s in &scales {
            hasher.update(s.to_le_bytes());
        }
        hasher.update(&qs);
        let sha256 = hex_digest(hasher.finalize());

        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_blocks,
            scales,
            qs,
            q_i8,
            sha256,
        }
    }

    /// Generate a synthetic i.i.d. random Q4 matrix with the EXACT same dimensions,
    /// block scales, and empirical symbol marginal distribution `P(q)` as `self`.
    pub fn matched_random_control(&self, seed: u64) -> Self {
        let mut counts = [0u64; 16];
        for &q in &self.q_i8 {
            counts[(q + 8) as usize] += 1;
        }
        let total: u64 = counts.iter().sum();
        let mut cdf = [0u64; 16];
        let mut acc = 0u64;
        for i in 0..16 {
            acc += counts[i];
            cdf[i] = acc;
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut q_i8 = vec![0i8; self.q_i8.len()];
        let mut qs = vec![0u8; self.qs.len()];

        for r in 0..self.rows {
            for b in 0..self.n_blocks {
                let q_off = (r * self.n_blocks + b) * 32;
                for k in 0..32 {
                    let u = rng.random_range(0..total);
                    let sym = cdf.partition_point(|&c| c <= u).min(15) as i8 - 8;
                    q_i8[q_off + k] = sym;
                }
                let p_off = (r * self.n_blocks + b) * 16;
                for j in 0..16 {
                    let lo = (q_i8[q_off + j] + 8) as u8;
                    let hi = (q_i8[q_off + j + 16] + 8) as u8;
                    qs[p_off + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }

        let mut hasher = Sha256::new();
        for s in &self.scales {
            hasher.update(s.to_le_bytes());
        }
        hasher.update(&qs);
        let sha256 = hex_digest(hasher.finalize());

        Self {
            name: format!("{}_random_control", self.name),
            rows: self.rows,
            cols: self.cols,
            n_blocks: self.n_blocks,
            scales: self.scales.clone(),
            qs,
            q_i8,
            sha256,
        }
    }

    /// Build a matching Latent0 `Q4Matrix` (`q4_g32`, exact integer over `F_P`) from FP32 weights.
    pub fn to_latent0_q4(m: &MatrixF32) -> Result<(latent0_kernel::Q4Matrix, Vec<i32>)> {
        let (mut q4, row_frac) = latent0_kernel::Q4Matrix::quantize_rows(&m.data, m.rows, m.cols)?;
        q4.pack4x32();
        Ok((q4, row_frac))
    }
}

pub fn hex_digest(bytes: impl AsRef<[u8]>) -> String {
    let mut s = String::with_capacity(bytes.as_ref().len() * 2);
    for &b in bytes.as_ref() {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let mut h = Sha256::new();
    h.update(&mmap[..]);
    Ok(hex_digest(h.finalize()))
}

pub fn sha256_f32(data: &[f32]) -> String {
    let mut h = Sha256::new();
    let bytes: &[u8] = bytemuck::cast_slice(data);
    h.update(bytes);
    hex_digest(h.finalize())
}

/// Locate a cached HF snapshot directory for a model repo id like `HuggingFaceTB/SmolLM2-135M-Instruct`.
pub fn find_hf_snapshot(repo_id: &str) -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME not set")?;
    let slug = format!("models--{}", repo_id.replace('/', "--"));
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(slug)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .with_context(|| format!("reading HF snapshot dir {}", snaps.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries
        .into_iter()
        .next()
        .with_context(|| format!("no snapshot found under {}", snaps.display()))
}

/// Memory-mapped single- or multi-shard safetensors reader (supports `model.safetensors` AND
/// sharded `model.safetensors.index.json` for 7B / 14B / 32B / 72B / MoE checkpoints!).
pub struct SafetensorsModel {
    pub model_id: String,
    pub path: PathBuf,
    shards: Vec<Mmap>,
    weight_map: std::collections::HashMap<String, usize>,
}

impl SafetensorsModel {
    pub fn open_hf(repo_id: &str) -> Result<Self> {
        let snap = find_hf_snapshot(repo_id)?;
        let single = snap.join("model.safetensors");
        if single.exists() {
            return Self::open(repo_id, &single);
        }
        let index_path = snap.join("model.safetensors.index.json");
        ensure!(
            index_path.exists(),
            "neither model.safetensors nor model.safetensors.index.json found in {}",
            snap.display()
        );
        let idx_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
        let wm = idx_json["weight_map"]
            .as_object()
            .context("missing weight_map in model.safetensors.index.json")?;
        let mut file_to_idx: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        let mut shard_files: Vec<String> = Vec::new();
        let mut weight_map = std::collections::HashMap::with_capacity(wm.len());
        for (tensor_name, fname_val) in wm {
            let fname = fname_val.as_str().context("weight_map filename not string")?;
            let sidx = if let Some(&existing) = file_to_idx.get(fname) {
                existing
            } else {
                let id = shard_files.len();
                file_to_idx.insert(fname.to_string(), id);
                shard_files.push(fname.to_string());
                id
            };
            weight_map.insert(tensor_name.clone(), sidx);
        }
        let mut shards = Vec::with_capacity(shard_files.len());
        for fname in &shard_files {
            let p = snap.join(fname);
            let file = File::open(&p).with_context(|| format!("open shard {}", p.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            shards.push(mmap);
        }
        Ok(Self {
            model_id: repo_id.to_string(),
            path: index_path,
            shards,
            weight_map,
        })
    }

    pub fn open(model_id: &str, path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self {
            model_id: model_id.to_string(),
            path: path.to_path_buf(),
            shards: vec![mmap],
            weight_map: std::collections::HashMap::new(),
        })
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    fn mmap_for(&self, tensor_name: &str) -> Result<&Mmap> {
        if self.shards.len() == 1 {
            return Ok(&self.shards[0]);
        }
        let &sidx = self
            .weight_map
            .get(tensor_name)
            .with_context(|| format!("tensor {tensor_name} not in index of {}", self.model_id))?;
        Ok(&self.shards[sidx])
    }

    pub fn file_sha256(&self) -> String {
        let mut h = Sha256::new();
        if self.shards.len() == 1 {
            h.update(&self.shards[0][..]);
        } else {
            // Fast deterministic index + shard-header digest for multi-GB sharded models
            if let Ok(idx_bytes) = std::fs::read(&self.path) {
                h.update(&idx_bytes);
            }
            for s in &self.shards {
                let n = s.len().min(65536);
                h.update(&s[..n]);
                h.update(&(s.len() as u64).to_le_bytes());
            }
        }
        hex_digest(h.finalize())
    }

    pub fn load_matrix_2d(&self, tensor_name: &str) -> Result<MatrixF32> {
        let mmap = self.mmap_for(tensor_name)?;
        let st = SafeTensors::deserialize(mmap)?;
        let view = st
            .tensor(tensor_name)
            .with_context(|| format!("tensor {tensor_name} not found in {}", self.model_id))?;
        let shape = view.shape();
        ensure!(
            shape.len() == 2,
            "expected 2D tensor for {tensor_name}, got shape {shape:?}"
        );
        let rows = shape[0];
        let cols = shape[1];
        let data = decode_to_f32(view.dtype(), view.data())?;
        let sha256 = sha256_f32(&data);
        Ok(MatrixF32 {
            name: tensor_name.to_string(),
            model_id: self.model_id.clone(),
            rows,
            cols,
            data,
            sha256,
        })
    }

    /// Load a single 2D slice `slice_idx` from a 3D tensor `[num_experts, rows, cols]` (e.g. Granite MoE).
    pub fn load_matrix_3d_slice(&self, tensor_name: &str, slice_idx: usize) -> Result<MatrixF32> {
        let mmap = self.mmap_for(tensor_name)?;
        let st = SafeTensors::deserialize(mmap)?;
        let view = st
            .tensor(tensor_name)
            .with_context(|| format!("tensor {tensor_name} not found in {}", self.model_id))?;
        let shape = view.shape();
        ensure!(
            shape.len() == 3,
            "expected 3D tensor for {tensor_name}, got shape {shape:?}"
        );
        ensure!(slice_idx < shape[0], "slice {slice_idx} out of range {}", shape[0]);
        let rows = shape[1];
        let cols = shape[2];
        let elem_bytes = match view.dtype() {
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            other => bail!("unsupported dtype {other:?}"),
        };
        let slice_elems = rows * cols;
        let off = slice_idx * slice_elems * elem_bytes;
        let raw = &view.data()[off..off + slice_elems * elem_bytes];
        let data = decode_to_f32(view.dtype(), raw)?;
        let sha256 = sha256_f32(&data);
        Ok(MatrixF32 {
            name: format!("{tensor_name}[{slice_idx}]"),
            model_id: self.model_id.clone(),
            rows,
            cols,
            data,
            sha256,
        })
    }

    pub fn load_vec_1d(&self, tensor_name: &str) -> Result<Vec<f32>> {
        let mmap = self.mmap_for(tensor_name)?;
        let st = SafeTensors::deserialize(mmap)?;
        let view = st.tensor(tensor_name)?;
        decode_to_f32(view.dtype(), view.data())
    }
}

fn decode_to_f32(dtype: Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype: {other:?}"),
    }
}

/// Representative suite of real weight matrices from SmolLM2-135M + Granite-3.1-1B-MoE.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatrixSpec {
    pub tag: String,
    pub model_id: String,
    pub tensor_name: String,
    pub expert_idx: Option<usize>,
    pub category: String,
}

pub fn representative_matrix_specs() -> Vec<MatrixSpec> {
    vec![
        // SmolLM2-135M Layer 0 (early) & Layer 15 (mid) & Layer 29 (late)
        MatrixSpec {
            tag: "smol135m_L0_q_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.0.self_attn.q_proj.weight".into(),
            expert_idx: None,
            category: "attn_q".into(),
        },
        MatrixSpec {
            tag: "smol135m_L0_k_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.0.self_attn.k_proj.weight".into(),
            expert_idx: None,
            category: "attn_k".into(),
        },
        MatrixSpec {
            tag: "smol135m_L0_v_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.0.self_attn.v_proj.weight".into(),
            expert_idx: None,
            category: "attn_v".into(),
        },
        MatrixSpec {
            tag: "smol135m_L0_o_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.0.self_attn.o_proj.weight".into(),
            expert_idx: None,
            category: "attn_o".into(),
        },
        MatrixSpec {
            tag: "smol135m_L15_q_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.15.self_attn.q_proj.weight".into(),
            expert_idx: None,
            category: "attn_q".into(),
        },
        MatrixSpec {
            tag: "smol135m_L15_gate_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.15.mlp.gate_proj.weight".into(),
            expert_idx: None,
            category: "mlp_gate".into(),
        },
        MatrixSpec {
            tag: "smol135m_L15_up_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.15.mlp.up_proj.weight".into(),
            expert_idx: None,
            category: "mlp_up".into(),
        },
        MatrixSpec {
            tag: "smol135m_L15_down_proj".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.layers.15.mlp.down_proj.weight".into(),
            expert_idx: None,
            category: "mlp_down".into(),
        },
        MatrixSpec {
            tag: "smol135m_lm_head".into(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            tensor_name: "model.embed_tokens.weight".into(),
            expert_idx: None,
            category: "lm_head".into(),
        },
        // Real MoE expert matrix from Granite-3.1-1B-A400M (32 experts/layer)
        MatrixSpec {
            tag: "granite1b_L0_moe_in_e0".into(),
            model_id: "ibm-granite/granite-3.1-1b-a400m-instruct".into(),
            tensor_name: "model.layers.0.block_sparse_moe.input_linear.weight".into(),
            expert_idx: Some(0),
            category: "moe_expert".into(),
        },
        MatrixSpec {
            tag: "granite1b_L0_moe_out_e0".into(),
            model_id: "ibm-granite/granite-3.1-1b-a400m-instruct".into(),
            tensor_name: "model.layers.0.block_sparse_moe.output_linear.weight".into(),
            expert_idx: Some(0),
            category: "moe_expert".into(),
        },
    ]
}

pub fn load_spec(spec: &MatrixSpec) -> Result<MatrixF32> {
    let model = SafetensorsModel::open_hf(&spec.model_id)?;
    let mut m = match spec.expert_idx {
        Some(idx) => model.load_matrix_3d_slice(&spec.tensor_name, idx)?,
        None => model.load_matrix_2d(&spec.tensor_name)?,
    };
    m.name = spec.tag.clone();
    Ok(m)
}

/// Measure numeric error between a reference output vector and candidate output vector.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErrorMetrics {
    pub rel_l2: f64,
    pub cosine_sim: f64,
    pub max_abs_err: f64,
    pub rmse: f64,
}

pub fn compute_error(reference: &[f32], candidate: &[f32]) -> ErrorMetrics {
    assert_eq!(reference.len(), candidate.len());
    let mut dot = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut n_cand = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let rf = r as f64;
        let cf = c as f64;
        let d = (rf - cf).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += (rf - cf) * (rf - cf);
        dot += rf * cf;
        n_ref += rf * rf;
        n_cand += cf * cf;
    }
    let rel_l2 = if n_ref > 0.0 { (diff_sq / n_ref).sqrt() } else { diff_sq.sqrt() };
    let cosine_sim = if n_ref > 0.0 && n_cand > 0.0 {
        dot / (n_ref.sqrt() * n_cand.sqrt())
    } else {
        1.0
    };
    let rmse = (diff_sq / reference.len().max(1) as f64).sqrt();
    ErrorMetrics {
        rel_l2,
        cosine_sim,
        max_abs_err: max_abs,
        rmse,
    }
}
