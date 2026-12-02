//! `.latent` v3 Format: 4 KiB Page-Aligned Layer-Chunked Self-Contained Executable Format
//! for Larger-Than-Memory In-Binary Streaming (User Request + Track L)!
//!
//! Features:
//! - Every transformer layer `0..L-1`, the embedding table, and the LM head are stored as
//!   independent **4 KiB page-aligned chunks** inside a single `.latent` v3 file (or appended
//!   directly onto the `latent-run` binary via `L0BUNDL3` trailer!).
//! - Embeddings are row-indexed `Q4_0_MSE` so token lookup reads ONLY 1 row (~1-2 KiB via `pread`)
//!   instead of loading 150-550 MiB of embedding weights into RAM!
//! - Optional per-chunk `zstd` compression for testing SSD-I/O vs CPU-decompression trade-off.
//! - Supports `Q4Repack4x32` (exact Q4_0_MSE) AND `GroupBitplaneMatrix (B=32/64/128)`!
//! - Fast streaming compilation: loads & quantizes ONE layer at a time from multi-shard safetensors
//!   and immediately writes its 4 KiB-aligned chunk to disk -> can compile a 7B, 14B, 32B, or 72B
//!   model in < 2 GiB compiler RAM!

use crate::bp_group::GroupBitplaneMatrix;
use crate::format::ModelArchMeta;
use crate::gptq::BitplaneGrid;
use crate::quant_ext::{quantize_q4_llamacpp, quantize_q4_mse};
use crate::weights::{MatrixQ4, Q4_BLOCK, SafetensorsModel, find_hf_snapshot, hex_digest};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const LATENT_V3_MAGIC: &[u8; 8] = b"LATENT03";
pub const BUNDLE_V3_TRAILER: &[u8; 8] = b"L0BUNDL3";
pub const PAGE_ALIGN: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V3WeightMode {
    Q4Repack4x32,
    Q4RepackFast,
    GroupBp3B64,
    GroupBp3B128,
    GroupBp4B64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkRef {
    /// Byte offset relative to start of the `.latent` v3 payload (ALWAYS 4 KiB page-aligned!)
    pub offset: u64,
    /// Stored byte length on disk (compressed if `compressed == true`)
    pub stored_len: u64,
    /// Uncompressed raw byte length
    pub raw_len: u64,
    pub compressed: bool,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatentV3Manifest {
    pub format_version: u32,
    pub arch: ModelArchMeta,
    pub weight_mode: V3WeightMode,
    pub group_size: usize,
    pub has_qkv_bias: bool,
    pub residual_rot_seed: Option<u64>,
    pub embed_row_bytes: usize,
    pub embed_chunk: ChunkRef,
    pub final_norm: Vec<f32>,
    pub lm_head_chunk: ChunkRef,
    pub lm_head_is_q4repack: bool,
    pub layer_chunks: Vec<ChunkRef>,
    pub max_layer_raw_bytes: usize,
    pub total_weight_bytes: usize,
}

/// Serialize a `MatrixQ4` directly into 4-row-repacked `Q4Repack4x32` raw bytes (`[n_row4][n_blocks][72B]`)
/// with a tiny 16-byte header (`[rows:u32, cols:u32, kind:u32=1, extra:u32=0]`).
pub fn serialize_q4_repack_op(q4: &MatrixQ4, dst: &mut Vec<u8>) {
    let rows = q4.rows;
    let cols = q4.cols;
    let nb = q4.n_blocks;
    let n_row4 = rows.div_ceil(4);
    dst.extend_from_slice(&(rows as u32).to_le_bytes());
    dst.extend_from_slice(&(cols as u32).to_le_bytes());
    dst.extend_from_slice(&1u32.to_le_bytes()); // kind = 1: Q4Repack4x32
    dst.extend_from_slice(&0u32.to_le_bytes());
    let start = dst.len();
    dst.resize(start + n_row4 * nb * 72, 0);
    for r4 in 0..n_row4 {
        for b in 0..nb {
            let blk = &mut dst[start + (r4 * nb + b) * 72..start + (r4 * nb + b + 1) * 72];
            for k in 0..4 {
                let r = r4 * 4 + k;
                if r < rows {
                    let rb = r * nb + b;
                    let sb = q4.scales[rb].to_le_bytes();
                    blk[k * 2] = sb[0];
                    blk[k * 2 + 1] = sb[1];
                    blk[8 + k * 16..8 + (k + 1) * 16]
                        .copy_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
                }
            }
        }
    }
}

/// Serialize a `GroupBitplaneMatrix` with 16-byte header (`[rows:u32, cols:u32, kind:u32=2, packed_meta:u32]`).
pub fn serialize_group_bp_op(gbp: &GroupBitplaneMatrix, dst: &mut Vec<u8>) {
    let grid_flag: u32 = match gbp.grid {
        BitplaneGrid::TwosComplement => 0,
        BitplaneGrid::BalancedOdd => 1,
    };
    let meta: u32 = (gbp.bits as u32) | ((gbp.group_size as u32) << 8) | (grid_flag << 24);
    dst.extend_from_slice(&(gbp.rows as u32).to_le_bytes());
    dst.extend_from_slice(&(gbp.cols as u32).to_le_bytes());
    dst.extend_from_slice(&2u32.to_le_bytes()); // kind = 2: GroupBitplaneMatrix
    dst.extend_from_slice(&meta.to_le_bytes());
    for s in &gbp.tiled_scales {
        dst.extend_from_slice(&s.to_le_bytes());
    }
    for plane in &gbp.planes {
        dst.extend_from_slice(plane);
    }
}

fn serialize_f32_vec(v: &[f32], dst: &mut Vec<u8>) {
    dst.extend_from_slice(&(v.len() as u32).to_le_bytes());
    dst.extend_from_slice(bytemuck::cast_slice(v));
}

fn serialize_opt_f32_vec(v: &Option<Vec<f32>>, dst: &mut Vec<u8>) {
    match v {
        Some(vec) => serialize_f32_vec(vec, dst),
        None => dst.extend_from_slice(&0u32.to_le_bytes()),
    }
}

/// Compile ANY locally cached HF Llama/Qwen2 model (135M, 360M, 1.5B, 7B, 14B, 32B, 72B!) into a
/// **4 KiB page-aligned layer-chunked `.latent` v3 package** using streaming one-layer-at-a-time
/// compilation (low compiler RAM even for 7B–72B models!).
pub fn compile_hf_to_latent_v3(
    repo_id: &str,
    out_path: &Path,
    mode: V3WeightMode,
    zstd_level: i32, // 0 = uncompressed (zero-copy mmap!), >0 = zstd per-layer chunks!
    max_layers_override: Option<usize>,
) -> Result<(LatentV3Manifest, usize)> {
    let snap = find_hf_snapshot(repo_id)?;
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(snap.join("config.json"))?)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let st = SafetensorsModel::open_hf(repo_id)?;

    let model_type = cfg["model_type"].as_str().unwrap_or("llama");
    let has_qkv_bias = model_type == "qwen2";
    let full_layers = cfg["num_hidden_layers"].as_u64().context("num_hidden_layers")? as usize;
    let n_layers = max_layers_override.unwrap_or(full_layers).min(full_layers);

    let arch = ModelArchMeta {
        model_id: repo_id.to_string(),
        source_sha256: st.file_sha256(),
        hidden_size: cfg["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: n_layers,
        num_attention_heads: cfg["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10000.0),
        tie_word_embeddings: cfg["tie_word_embeddings"].as_bool().unwrap_or(true),
        bos_token_id: cfg["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };

    let group_size = match mode {
        V3WeightMode::Q4Repack4x32 | V3WeightMode::Q4RepackFast => 32,
        V3WeightMode::GroupBp3B64 | V3WeightMode::GroupBp4B64 => 64,
        V3WeightMode::GroupBp3B128 => 128,
    };

    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    // Write chunks into a temporary payload file first, then prepend fixed header + manifest!
    let tmp_payload = out_path.with_extension("v3.payload.tmp");
    let pf = File::create(&tmp_payload)?;
    let mut pw = BufWriter::with_capacity(8 * 1024 * 1024, pf);
    let mut cur_off = 0u64;

    let write_chunk = |pw: &mut BufWriter<File>, cur_off: &mut u64, raw: &[u8], compress: bool| -> Result<ChunkRef> {
        let pad = ((PAGE_ALIGN - (*cur_off % PAGE_ALIGN)) % PAGE_ALIGN) as usize;
        if pad > 0 {
            pw.write_all(&vec![0u8; pad])?;
            *cur_off += pad as u64;
        }
        let offset = *cur_off;
        let stored_vec: std::borrow::Cow<[u8]> = if compress && zstd_level > 0 {
            std::borrow::Cow::Owned(zstd::bulk::compress(raw, zstd_level)?)
        } else {
            std::borrow::Cow::Borrowed(raw)
        };
        let mut h = Sha256::new();
        h.update(&stored_vec);
        let sha = hex_digest(h.finalize());
        pw.write_all(&stored_vec)?;
        *cur_off += stored_vec.len() as u64;
        Ok(ChunkRef {
            offset,
            stored_len: stored_vec.len() as u64,
            raw_len: raw.len() as u64,
            compressed: compress && zstd_level > 0,
            sha256: sha,
        })
    };

    // 1. Embedding chunk (uncompressed row-indexed Q4_0 so single-row `pread` is O(1) = ~1-2 KiB!)
    let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let emb_q4 = if mode == V3WeightMode::Q4RepackFast {
        quantize_q4_llamacpp(&embed_m)
    } else {
        quantize_q4_mse(&embed_m)
    };
    let embed_row_bytes = emb_q4.n_blocks * 18;
    let mut emb_raw = Vec::with_capacity(emb_q4.rows * embed_row_bytes);
    for rb in 0..(emb_q4.rows * emb_q4.n_blocks) {
        emb_raw.extend_from_slice(&emb_q4.scales[rb].to_le_bytes());
        emb_raw.extend_from_slice(&emb_q4.qs[rb * 16..(rb + 1) * 16]);
    }
    let embed_chunk = write_chunk(&mut pw, &mut cur_off, &emb_raw, false)?;
    drop(emb_raw);

    // 2. LM head chunk (always Q4Repack4x32 for fast top-quality vocab projection!)
    let mut lm_raw = Vec::new();
    if arch.tie_word_embeddings {
        serialize_q4_repack_op(&emb_q4, &mut lm_raw);
        drop(embed_m);
        drop(emb_q4);
    } else {
        drop(embed_m);
        drop(emb_q4);
        let lm_m = st.load_matrix_2d("lm_head.weight")?;
        let lm_q4 = if mode == V3WeightMode::Q4RepackFast {
            quantize_q4_llamacpp(&lm_m)
        } else {
            quantize_q4_mse(&lm_m)
        };
        serialize_q4_repack_op(&lm_q4, &mut lm_raw);
    }
    let lm_head_chunk = write_chunk(&mut pw, &mut cur_off, &lm_raw, zstd_level > 0)?;
    drop(lm_raw);

    let final_norm = st.load_vec_1d("model.norm.weight")?;

    // 3. Stream ONE layer at a time -> quantize -> serialize -> write 4 KiB-aligned chunk -> drop!
    let mut layer_chunks = Vec::with_capacity(n_layers);
    let mut max_layer_raw_bytes = 0usize;
    let mut total_weight_bytes = embed_chunk.stored_len as usize + lm_head_chunk.stored_len as usize;

    let encode_mat = |name: &str, buf: &mut Vec<u8>| -> Result<()> {
        let m = st.load_matrix_2d(name)?;
        match mode {
            V3WeightMode::Q4Repack4x32 => {
                let q4 = quantize_q4_mse(&m);
                serialize_q4_repack_op(&q4, buf);
            }
            V3WeightMode::Q4RepackFast => {
                let q4 = quantize_q4_llamacpp(&m);
                serialize_q4_repack_op(&q4, buf);
            }
            V3WeightMode::GroupBp3B64 => {
                let gbp = GroupBitplaneMatrix::compile(&m, 3, 64, BitplaneGrid::BalancedOdd, None, None, 0.0);
                serialize_group_bp_op(&gbp, buf);
            }
            V3WeightMode::GroupBp3B128 => {
                let gbp = GroupBitplaneMatrix::compile(&m, 3, 128, BitplaneGrid::BalancedOdd, None, None, 0.0);
                serialize_group_bp_op(&gbp, buf);
            }
            V3WeightMode::GroupBp4B64 => {
                let gbp = GroupBitplaneMatrix::compile(&m, 4, 64, BitplaneGrid::TwosComplement, None, None, 0.0);
                serialize_group_bp_op(&gbp, buf);
            }
        }
        Ok(())
    };

    for l in 0..n_layers {
        let mut lbuf = Vec::with_capacity(16 * 1024 * 1024);
        serialize_f32_vec(&st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?, &mut lbuf);
        serialize_f32_vec(&st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?, &mut lbuf);
        let q_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None };
        let k_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None };
        let v_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None };
        serialize_opt_f32_vec(&q_bias, &mut lbuf);
        serialize_opt_f32_vec(&k_bias, &mut lbuf);
        serialize_opt_f32_vec(&v_bias, &mut lbuf);
        serialize_opt_f32_vec(&None, &mut lbuf); // down_hadamard_signs

        encode_mat(&format!("model.layers.{l}.self_attn.q_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.self_attn.k_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.self_attn.v_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.self_attn.o_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.mlp.gate_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.mlp.up_proj.weight"), &mut lbuf)?;
        encode_mat(&format!("model.layers.{l}.mlp.down_proj.weight"), &mut lbuf)?;

        max_layer_raw_bytes = max_layer_raw_bytes.max(lbuf.len());
        let cref = write_chunk(&mut pw, &mut cur_off, &lbuf, zstd_level > 0)?;
        total_weight_bytes += cref.stored_len as usize;
        layer_chunks.push(cref);
    }
    pw.flush()?;
    drop(pw);

    // 4. Assemble final `.latent` v3 file: [Header + Manifest + Tokenizer + Pad4K] + [Payload]
    let manifest = LatentV3Manifest {
        format_version: 3,
        arch,
        weight_mode: mode,
        group_size,
        has_qkv_bias,
        residual_rot_seed: None,
        embed_row_bytes,
        embed_chunk,
        final_norm,
        lm_head_chunk,
        lm_head_is_q4repack: true,
        layer_chunks,
        max_layer_raw_bytes,
        total_weight_bytes,
    };
    let man_bytes = serde_json::to_vec(&manifest)?;

    let out_f = File::create(out_path)?;
    let mut ow = BufWriter::with_capacity(8 * 1024 * 1024, out_f);
    ow.write_all(LATENT_V3_MAGIC)?;
    ow.write_all(&3u32.to_le_bytes())?;
    ow.write_all(&(man_bytes.len() as u32).to_le_bytes())?;
    ow.write_all(&man_bytes)?;
    ow.write_all(&(tok_bytes.len() as u32).to_le_bytes())?;
    ow.write_all(&tok_bytes)?;

    let hdr_len = 8 + 4 + 4 + man_bytes.len() + 4 + tok_bytes.len();
    let pad = ((PAGE_ALIGN as usize) - (hdr_len % PAGE_ALIGN as usize)) % PAGE_ALIGN as usize;
    if pad > 0 {
        ow.write_all(&vec![0u8; pad])?;
    }
    let payload_start = hdr_len + pad;

    // Stream copy tmp_payload -> out_path in 8 MiB chunks (zero huge RAM copy!)
    let mut src_f = File::open(&tmp_payload)?;
    let mut copy_buf = vec![0u8; 8 * 1024 * 1024];
    let mut payload_len = 0usize;
    loop {
        let n = src_f.read(&mut copy_buf)?;
        if n == 0 { break; }
        ow.write_all(&copy_buf[..n])?;
        payload_len += n;
    }
    ow.flush()?;
    let _ = std::fs::remove_file(&tmp_payload);

    Ok((manifest, payload_start + payload_len))
}

/// Bundle a runtime binary + `.latent` v3 package into a single self-contained native executable
/// with **4 KiB page-aligned payload start** so the binary can `mmap` or `pread` its own layer
/// chunks directly without copying!
pub fn bundle_v3_standalone_executable(
    runtime_bin: &Path,
    latent_v3_pkg: &Path,
    out_exe: &Path,
) -> Result<(usize, usize, usize)> {
    let bin_bytes = std::fs::read(runtime_bin)?;
    if let Some(p) = out_exe.parent() {
        std::fs::create_dir_all(p)?;
    }
    let f = File::create(out_exe)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    w.write_all(&bin_bytes)?;
    // Pad runtime binary to 4 KiB page boundary so every embedded layer chunk stays 4 KiB page-aligned!
    let pad = ((PAGE_ALIGN as usize) - (bin_bytes.len() % PAGE_ALIGN as usize)) % PAGE_ALIGN as usize;
    if pad > 0 {
        w.write_all(&vec![0u8; pad])?;
    }
    let pkg_start = bin_bytes.len() + pad;
    let mut pkg_f = File::open(latent_v3_pkg)?;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut pkg_len = 0u64;
    loop {
        let n = pkg_f.read(&mut buf)?;
        if n == 0 { break; }
        w.write_all(&buf[..n])?;
        pkg_len += n as u64;
    }
    // Trailer: [u64 pkg_start][u64 pkg_len][8B magic b"L0BUNDL3"] = 24 bytes
    w.write_all(&(pkg_start as u64).to_le_bytes())?;
    w.write_all(&pkg_len.to_le_bytes())?;
    w.write_all(BUNDLE_V3_TRAILER)?;
    w.flush()?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(out_exe)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(out_exe, perms)?;
    }

    Ok((bin_bytes.len(), pkg_len as usize, pkg_start + pkg_len as usize + 24))
}

/// Handle to an opened `.latent` v3 package (either standalone file OR embedded inside the running executable!)
/// that reads ONLY the manifest & tokenizer at startup (`< 10 ms` cold startup even for a 40 GiB model!).
pub struct LatentV3Handle {
    pub file: File,
    pub manifest: LatentV3Manifest,
    pub tokenizer_json: Vec<u8>,
    pub payload_base_offset: u64, // Absolute file offset of the 4 KiB-aligned payload section!
    pub file_bytes: u64,
    pub code_bytes: u64,
}

impl LatentV3Handle {
    pub fn open_embedded_or_file(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let total_len = f.metadata()?.len();

        // Check for L0BUNDL3 trailer first (self-contained executable!)
        let (pkg_offset, code_bytes) = if total_len >= 24 {
            f.seek(SeekFrom::End(-24))?;
            let mut tr = [0u8; 24];
            f.read_exact(&mut tr)?;
            if &tr[16..24] == BUNDLE_V3_TRAILER {
                let start = u64::from_le_bytes(tr[0..8].try_into().unwrap());
                (start, start)
            } else {
                (0u64, 0u64)
            }
        } else {
            (0u64, 0u64)
        };

        f.seek(SeekFrom::Start(pkg_offset))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        ensure!(&magic == LATENT_V3_MAGIC, "invalid .latent v3 magic in {}", path.display());

        let mut u4 = [0u8; 4];
        f.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        ensure!(ver == 3, "expected .latent v3, got v{ver}");

        f.read_exact(&mut u4)?;
        let man_len = u32::from_le_bytes(u4) as usize;
        let mut man_buf = vec![0u8; man_len];
        f.read_exact(&mut man_buf)?;
        let manifest: LatentV3Manifest = serde_json::from_slice(&man_buf)?;

        f.read_exact(&mut u4)?;
        let tok_len = u32::from_le_bytes(u4) as usize;
        let mut tok_buf = vec![0u8; tok_len];
        f.read_exact(&mut tok_buf)?;

        let hdr_len = (8 + 4 + 4 + man_len + 4 + tok_len) as u64;
        let pad = (PAGE_ALIGN - (hdr_len % PAGE_ALIGN)) % PAGE_ALIGN;
        let payload_base_offset = pkg_offset + hdr_len + pad;

        Ok(Self {
            file: f,
            manifest,
            tokenizer_json: tok_buf,
            payload_base_offset,
            file_bytes: total_len,
            code_bytes,
        })
    }

    /// Unused helper guard for Q4_BLOCK reference
    pub fn q4_block_size() -> usize {
        Q4_BLOCK
    }
}
