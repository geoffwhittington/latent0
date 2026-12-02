//! Pure-Rust Zero-Dependency HF Safetensors -> GGUF v3 Exporter (Track A).
//!
//! Exports any locally cached Llama (SmolLM2-135M / 360M) or Qwen2 (Qwen2.5-0.5B / 1.5B / 7B / 14B)
//! checkpoint into a 100% spec-compliant GGUF v3 file in either:
//! - `GgufExportMode::F16`: clean F16 master GGUF for `llama-quantize` (`Q8_0`, `Q4_0`, `Q4_K_M`,
//!   `Q3_K_M`, `IQ4_NL`, `IQ3_XXS`, `IQ2_XXS`, etc.)
//! - `GgufExportMode::ExactQ4Mse`: exports the **EXACT BIT-IDENTICAL** `quantize_q4_mse` weights
//!   used by Latent0's `q4_mse_fused` and `bp4_exact_fused` kernels so `llama.cpp` vs Latent0 can
//!   be benchmarked on 100% mathematically identical quantized weights (Track A Category 1)!

use crate::quant_ext::quantize_q4_mse;
use crate::weights::{MatrixF32, SafetensorsModel, find_hf_snapshot};
use anyhow::{Context, Result, bail};
use half::f16;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufExportMode {
    F16,
    ExactQ4Mse,
}

enum MetaVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
}

fn write_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u64).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}

fn write_kv(w: &mut Vec<u8>, key: &str, val: &MetaVal) {
    write_str(w, key);
    match val {
        MetaVal::U32(v) => {
            w.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
            w.extend_from_slice(&v.to_le_bytes());
        }
        MetaVal::F32(v) => {
            w.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
            w.extend_from_slice(&v.to_le_bytes());
        }
        MetaVal::Bool(v) => {
            w.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
            w.push(if *v { 1 } else { 0 });
        }
        MetaVal::Str(s) => {
            w.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            write_str(w, s);
        }
        MetaVal::StrArray(arr) => {
            w.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            w.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            w.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for s in arr {
                write_str(w, s);
            }
        }
        MetaVal::I32Array(arr) => {
            w.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            w.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
            w.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for &v in arr {
                w.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// Permute HF half-split RoPE rows `[n_heads, 2, head_dim/2, hidden]` into GGML interleaved
/// `[n_heads, head_dim/2, 2, hidden]` required by `llama.cpp` for `LLM_ARCH_LLAMA`!
/// (NOT applied to `qwen2`, which uses NeoX half-split RoPE natively in `llama.cpp`!)
fn permute_llama_rope_rows(m: &MatrixF32, n_heads: usize) -> MatrixF32 {
    let rows = m.rows;
    let cols = m.cols;
    let head_dim = rows / n_heads;
    let half = head_dim / 2;
    let mut out = vec![0.0f32; rows * cols];
    for h in 0..n_heads {
        for i in 0..half {
            let src0 = h * head_dim + i;
            let src1 = h * head_dim + half + i;
            let dst0 = h * head_dim + 2 * i;
            let dst1 = h * head_dim + 2 * i + 1;
            out[dst0 * cols..(dst0 + 1) * cols].copy_from_slice(&m.data[src0 * cols..(src0 + 1) * cols]);
            out[dst1 * cols..(dst1 + 1) * cols].copy_from_slice(&m.data[src1 * cols..(src1 + 1) * cols]);
        }
    }
    MatrixF32 {
        name: m.name.clone(),
        model_id: m.model_id.clone(),
        rows,
        cols,
        data: out,
        sha256: String::new(),
    }
}

struct TensorPlan {
    gguf_name: String,
    hf_name: String,
    dims: Vec<u64>, // GGML order: [ne0 (cols), ne1 (rows)]
    ggml_type: u32,
    byte_len: u64,
    offset: u64,
    permute_heads: Option<usize>,
    is_1d: bool,
}

fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) & !(a - 1)
}

/// Export a locally cached HuggingFace model to a GGUF v3 file (streaming tensor-by-tensor so even
/// 7B/14B models export cleanly with tiny RAM footprint!).
pub fn export_hf_to_gguf(repo_id: &str, out_path: &Path, mode: GgufExportMode) -> Result<usize> {
    let snap = find_hf_snapshot(repo_id)?;
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(snap.join("config.json"))?)?;
    let tok_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(snap.join("tokenizer.json"))?)?;
    let st = SafetensorsModel::open_hf(repo_id)?;

    let model_type = cfg["model_type"].as_str().unwrap_or("llama");
    let (gguf_arch, pre_tok, has_qkv_bias, needs_llama_rope_perm) = match model_type {
        "llama" => ("llama", "smollm", false, true),
        "qwen2" => ("qwen2", "qwen2", true, false),
        other => bail!("unsupported model_type '{other}' for GGUF export"),
    };

    let hidden = cfg["hidden_size"].as_u64().context("hidden_size")? as usize;
    let inter = cfg["intermediate_size"].as_u64().context("intermediate_size")? as usize;
    let n_layers = cfg["num_hidden_layers"].as_u64().context("num_hidden_layers")? as usize;
    let n_heads = cfg["num_attention_heads"].as_u64().context("num_attention_heads")? as usize;
    let n_kv = cfg["num_key_value_heads"].as_u64().context("num_key_value_heads")? as usize;
    let head_dim = hidden / n_heads;
    let kv_dim = n_kv * head_dim;
    let vocab_size = cfg["vocab_size"].as_u64().context("vocab_size")? as usize;
    let ctx_len = cfg["max_position_embeddings"].as_u64().unwrap_or(4096).min(32768) as u32;
    let rms_eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
    let rope_theta = cfg["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
    let tied = cfg["tie_word_embeddings"].as_bool().unwrap_or(true);
    let bos_id = cfg["bos_token_id"].as_u64().unwrap_or(0) as u32;
    let eos_id = cfg["eos_token_id"].as_u64().unwrap_or(2) as u32;

    // Parse BPE vocab + added_tokens + merges from tokenizer.json
    let mut tokens = vec![String::new(); vocab_size];
    let mut token_types = vec![1i32; vocab_size]; // 1 = NORMAL
    if let Some(vocab_obj) = tok_json["model"]["vocab"].as_object() {
        for (tok_str, id_val) in vocab_obj {
            if let Some(id) = id_val.as_u64() {
                let idx = id as usize;
                if idx < vocab_size {
                    tokens[idx] = tok_str.clone();
                }
            }
        }
    }
    if let Some(added) = tok_json["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                let idx = id as usize;
                if idx < vocab_size {
                    tokens[idx] = content.to_string();
                    let special = item["special"].as_bool().unwrap_or(false);
                    token_types[idx] = if special { 3 } else { 4 }; // 3=CONTROL, 4=USER_DEFINED
                }
            }
        }
    }
    for (i, t) in tokens.iter_mut().enumerate() {
        if t.is_empty() {
            *t = format!("<|unused_{i}|>");
            token_types[i] = 3;
        }
    }
    let mut merges = Vec::new();
    if let Some(m_arr) = tok_json["model"]["merges"].as_array() {
        for item in m_arr {
            if let Some(s) = item.as_str() {
                merges.push(s.to_string());
            } else if let Some(pair) = item.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.push(format!("{a} {b}"));
                    }
                }
            }
        }
    }

    let file_type = match mode {
        GgufExportMode::F16 => 1u32,
        GgufExportMode::ExactQ4Mse => 2u32,
    };

    let kvs: Vec<(String, MetaVal)> = vec![
        ("general.architecture".into(), MetaVal::Str(gguf_arch.into())),
        ("general.name".into(), MetaVal::Str(repo_id.into())),
        ("general.file_type".into(), MetaVal::U32(file_type)),
        ("general.alignment".into(), MetaVal::U32(GGUF_ALIGNMENT as u32)),
        (format!("{gguf_arch}.context_length"), MetaVal::U32(ctx_len)),
        (format!("{gguf_arch}.embedding_length"), MetaVal::U32(hidden as u32)),
        (format!("{gguf_arch}.block_count"), MetaVal::U32(n_layers as u32)),
        (format!("{gguf_arch}.feed_forward_length"), MetaVal::U32(inter as u32)),
        (format!("{gguf_arch}.attention.head_count"), MetaVal::U32(n_heads as u32)),
        (format!("{gguf_arch}.attention.head_count_kv"), MetaVal::U32(n_kv as u32)),
        (format!("{gguf_arch}.attention.layer_norm_rms_epsilon"), MetaVal::F32(rms_eps)),
        (format!("{gguf_arch}.rope.freq_base"), MetaVal::F32(rope_theta)),
        (format!("{gguf_arch}.vocab_size"), MetaVal::U32(vocab_size as u32)),
        ("tokenizer.ggml.model".into(), MetaVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), MetaVal::Str(pre_tok.into())),
        ("tokenizer.ggml.tokens".into(), MetaVal::StrArray(tokens)),
        ("tokenizer.ggml.token_type".into(), MetaVal::I32Array(token_types)),
        ("tokenizer.ggml.merges".into(), MetaVal::StrArray(merges)),
        ("tokenizer.ggml.bos_token_id".into(), MetaVal::U32(bos_id)),
        ("tokenizer.ggml.eos_token_id".into(), MetaVal::U32(eos_id)),
        ("tokenizer.ggml.add_bos_token".into(), MetaVal::Bool(false)),
    ];

    // Plan all tensors & exact aligned offsets
    let weight_ggml_type = match mode {
        GgufExportMode::F16 => GGML_TYPE_F16,
        GgufExportMode::ExactQ4Mse => GGML_TYPE_Q4_0,
    };
    let bytes_for_2d = |rows: usize, cols: usize, ty: u32| -> u64 {
        match ty {
            GGML_TYPE_F16 => (rows * cols * 2) as u64,
            GGML_TYPE_Q4_0 => (rows * (cols / 32) * 18) as u64,
            _ => (rows * cols * 4) as u64,
        }
    };

    let mut plans: Vec<TensorPlan> = Vec::new();
    let mut cur_off = 0u64;
    let push_2d = |plans: &mut Vec<TensorPlan>, cur_off: &mut u64, gguf_name: String, hf_name: String, rows: usize, cols: usize, ty: u32, perm: Option<usize>| {
        let off = align_up(*cur_off, GGUF_ALIGNMENT as u64);
        let blen = bytes_for_2d(rows, cols, ty);
        *cur_off = off + blen;
        plans.push(TensorPlan {
            gguf_name,
            hf_name,
            dims: vec![cols as u64, rows as u64],
            ggml_type: ty,
            byte_len: blen,
            offset: off,
            permute_heads: perm,
            is_1d: false,
        });
    };
    let push_1d = |plans: &mut Vec<TensorPlan>, cur_off: &mut u64, gguf_name: String, hf_name: String, len: usize| {
        let off = align_up(*cur_off, GGUF_ALIGNMENT as u64);
        let blen = (len * 4) as u64;
        *cur_off = off + blen;
        plans.push(TensorPlan {
            gguf_name,
            hf_name,
            dims: vec![len as u64],
            ggml_type: GGML_TYPE_F32,
            byte_len: blen,
            offset: off,
            permute_heads: None,
            is_1d: true,
        });
    };

    // Embedding + optional untied output head + final norm
    push_2d(&mut plans, &mut cur_off, "token_embd.weight".into(), "model.embed_tokens.weight".into(), vocab_size, hidden, weight_ggml_type, None);
    if !tied {
        push_2d(&mut plans, &mut cur_off, "output.weight".into(), "lm_head.weight".into(), vocab_size, hidden, weight_ggml_type, None);
    }
    push_1d(&mut plans, &mut cur_off, "output_norm.weight".into(), "model.norm.weight".into(), hidden);

    for l in 0..n_layers {
        push_1d(&mut plans, &mut cur_off, format!("blk.{l}.attn_norm.weight"), format!("model.layers.{l}.input_layernorm.weight"), hidden);
        push_1d(&mut plans, &mut cur_off, format!("blk.{l}.ffn_norm.weight"), format!("model.layers.{l}.post_attention_layernorm.weight"), hidden);
        push_2d(
            &mut plans, &mut cur_off,
            format!("blk.{l}.attn_q.weight"),
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            hidden, hidden, weight_ggml_type,
            if needs_llama_rope_perm { Some(n_heads) } else { None },
        );
        push_2d(
            &mut plans, &mut cur_off,
            format!("blk.{l}.attn_k.weight"),
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            kv_dim, hidden, weight_ggml_type,
            if needs_llama_rope_perm { Some(n_kv) } else { None },
        );
        push_2d(&mut plans, &mut cur_off, format!("blk.{l}.attn_v.weight"), format!("model.layers.{l}.self_attn.v_proj.weight"), kv_dim, hidden, weight_ggml_type, None);
        push_2d(&mut plans, &mut cur_off, format!("blk.{l}.attn_output.weight"), format!("model.layers.{l}.self_attn.o_proj.weight"), hidden, hidden, weight_ggml_type, None);
        if has_qkv_bias {
            push_1d(&mut plans, &mut cur_off, format!("blk.{l}.attn_q.bias"), format!("model.layers.{l}.self_attn.q_proj.bias"), hidden);
            push_1d(&mut plans, &mut cur_off, format!("blk.{l}.attn_k.bias"), format!("model.layers.{l}.self_attn.k_proj.bias"), kv_dim);
            push_1d(&mut plans, &mut cur_off, format!("blk.{l}.attn_v.bias"), format!("model.layers.{l}.self_attn.v_proj.bias"), kv_dim);
        }
        push_2d(&mut plans, &mut cur_off, format!("blk.{l}.ffn_gate.weight"), format!("model.layers.{l}.mlp.gate_proj.weight"), inter, hidden, weight_ggml_type, None);
        push_2d(&mut plans, &mut cur_off, format!("blk.{l}.ffn_up.weight"), format!("model.layers.{l}.mlp.up_proj.weight"), inter, hidden, weight_ggml_type, None);
        push_2d(&mut plans, &mut cur_off, format!("blk.{l}.ffn_down.weight"), format!("model.layers.{l}.mlp.down_proj.weight"), hidden, inter, weight_ggml_type, None);
    }

    // Build header bytes in memory
    let mut hdr = Vec::with_capacity(4 * 1024 * 1024);
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(plans.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_kv(&mut hdr, k, v);
    }
    for tp in &plans {
        write_str(&mut hdr, &tp.gguf_name);
        hdr.extend_from_slice(&(tp.dims.len() as u32).to_le_bytes());
        for &d in &tp.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&tp.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&tp.offset.to_le_bytes());
    }
    while hdr.len() % GGUF_ALIGNMENT != 0 {
        hdr.push(0);
    }

    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let f = File::create(out_path).with_context(|| format!("create {}", out_path.display()))?;
    let mut bw = BufWriter::with_capacity(8 * 1024 * 1024, f);
    bw.write_all(&hdr)?;

    // Stream each tensor one by one (low peak memory even for 7B/14B models!)
    let mut written_data = 0u64;
    for tp in &plans {
        while written_data < tp.offset {
            bw.write_all(&[0u8])?;
            written_data += 1;
        }
        if tp.is_1d {
            let v = st.load_vec_1d(&tp.hf_name)?;
            let raw: &[u8] = bytemuck::cast_slice(&v);
            debug_assert_eq!(raw.len() as u64, tp.byte_len);
            bw.write_all(raw)?;
            written_data += raw.len() as u64;
        } else {
            let mut m = st.load_matrix_2d(&tp.hf_name)?;
            if let Some(nh) = tp.permute_heads {
                m = permute_llama_rope_rows(&m, nh);
            }
            match tp.ggml_type {
                GGML_TYPE_F16 => {
                    let mut raw = Vec::with_capacity(m.data.len() * 2);
                    for &v in &m.data {
                        raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                    }
                    debug_assert_eq!(raw.len() as u64, tp.byte_len);
                    bw.write_all(&raw)?;
                    written_data += raw.len() as u64;
                }
                GGML_TYPE_Q4_0 => {
                    // Exact bit-identical Q4_0_MSE blocks (2B f16 scale + 16B packed nibbles per 32 weights)!
                    let q4 = quantize_q4_mse(&m);
                    let mut raw = Vec::with_capacity(q4.packed_bytes());
                    for rb in 0..(q4.rows * q4.n_blocks) {
                        raw.extend_from_slice(&q4.scales[rb].to_le_bytes());
                        raw.extend_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
                    }
                    debug_assert_eq!(raw.len() as u64, tp.byte_len);
                    bw.write_all(&raw)?;
                    written_data += raw.len() as u64;
                }
                _ => unreachable!(),
            }
        }
    }
    bw.flush()?;
    Ok((hdr.len() as u64 + written_data) as usize)
}
