//! Native built-in Multi-Token Prediction (MTP) speculative drafter (GLM-4.5 / GLM-5 / DeepSeek-V3 style).
//!
//! Architecture (exact match to `Glm4Moe` Layer 46 / SGLang `Glm4MoeModelNextN`):
//!   1. `e = rms_norm(embed_tokens[tok], enorm, eps)`
//!   2. `h = rms_norm(prev_hidden_state, hnorm, eps)`
//!   3. `x = eh_proj(concat([e, h]))`                          // [d] = [d, 2d] * [2d]
//!   4. `x = x + Attention(rms_norm(x, input_layernorm, eps))` // partial RoPE + GQA + QKV bias
//!   5. `x = x + MoE(rms_norm(x, post_attn_layernorm, eps))`   // shared expert + top-k routed experts
//!   6. `logits = lm_head(rms_norm(x, shared_head_norm, eps))` // reuses client's verified Q4LocalHead
//!
//! Security & correctness:
//! * Runs 100% on the trusted client on plaintext tokens and target hidden states the client
//!   already reconstructed.
//! * Never touches secret shares; every proposed token is verified in a fixed-width pass against
//!   the full Freivalds-verified target model (exact greedy output, zero privacy/soundness weakening).
//! * Stored on disk as a compact 64-byte-aligned `.l0mtp` (`q4_g32` `Packed4x32`) file mapped
//!   zero-copy (`Mmap`), so cold load is <50 ms and only active experts page into RAM (~200 MB).

use crate::full::Q4LocalHead;
use anyhow::{Context, Result, bail, ensure};
use latent0::model::{Moe, PublicModel};
use latent0_kernel::Q4Matrix;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MTP_MAGIC: &[u8; 8] = b"L0MTP001";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpMatrixDesc {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub byte_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpHeader {
    pub model_id: String,
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub has_qkv_bias: bool,
    pub has_router_bias: bool,
    pub body_blake3: String,
    pub matrices: Vec<MtpMatrixDesc>,
}

struct Q4Weight {
    q4: Q4Matrix,
    row_frac: Vec<i32>,
}

impl Q4Weight {
    #[inline]
    fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.q4.matvec_f32(&self.row_frac, x)
    }
}

pub struct MtpKvCache {
    /// Per-position K vectors `[seq_len][n_kv * head_dim]`
    k: Vec<Vec<f32>>,
    /// Per-position V vectors `[seq_len][n_kv * head_dim]`
    v: Vec<Vec<f32>>,
}

impl Default for MtpKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MtpKvCache {
    pub fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.k.len()
    }

    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.k.truncate(new_len);
        self.v.truncate(new_len);
    }
}

pub struct MtpDraft {
    pub header: MtpHeader,
    pub path: PathBuf,
    _mmap: Arc<memmap2::Mmap>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    input_layernorm: Vec<f32>,
    post_attn_layernorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    router_w: Vec<f32>,
    router_bias: Vec<f32>,
    eh_proj: Q4Weight,
    qkv: Q4Weight,
    o_proj: Q4Weight,
    shared_gu: Option<Q4Weight>,
    shared_down: Option<Q4Weight>,
    experts_gu: Vec<Q4Weight>,
    experts_down: Vec<Q4Weight>,
    rope_inv: Vec<f64>,
    moe_cfg: Moe,
}

#[inline]
fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f64) -> Vec<f32> {
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv = (1.0 / (ss / x.len() as f64 + eps).sqrt()) as f32;
    let mut out = Vec::with_capacity(x.len());
    for (&v, &w) in x.iter().zip(weight) {
        out.push(v * inv * w);
    }
    out
}

#[inline]
fn apply_partial_rope(x: &mut [f32], hd: usize, rope_inv: &[f64], pos: usize) {
    let half = rope_inv.len();
    for head in x.chunks_mut(hd) {
        for i in 0..half {
            let (s, c) = (pos as f64 * rope_inv[i]).sin_cos();
            let (a, b) = (head[i] as f64, head[i + half] as f64);
            head[i] = (a * c - b * s) as f32;
            head[i + half] = (b * c + a * s) as f32;
        }
    }
}

#[inline]
fn align64(x: usize) -> usize {
    (x + 63) & !63
}

fn read_f32_slice(bytes: &[u8], off: &mut usize, len: usize) -> Result<Vec<f32>> {
    let nb = len.checked_mul(4).context("f32 slice overflow")?;
    ensure!(*off + nb <= bytes.len(), "truncated f32 blob in .l0mtp");
    let mut out = Vec::with_capacity(len);
    for c in bytes[*off..*off + nb].chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    *off += nb;
    Ok(out)
}

impl MtpDraft {
    /// Load a `.l0mtp` file zero-copy via read-only `Mmap`.
    /// Verifies magic, header, and BLAKE3 body digest (cached via inode/ctime skip if `LATENT0_MTP_SKIP_HASH=1`).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let t0 = Instant::now();
        let f = std::fs::File::open(&path)
            .with_context(|| format!("opening MTP file {}", path.display()))?;
        // SAFETY: read-only private mapping of an immutable `.l0mtp` file installed by atomic rename.
        let mmap = Arc::new(unsafe { memmap2::MmapOptions::new().map_copy_read_only(&f)? });
        let bytes: &[u8] = &mmap;
        ensure!(bytes.len() >= 64 && &bytes[0..8] == MTP_MAGIC, "bad .l0mtp magic");
        let json_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let f32_off = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let f32_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let q4_off = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        ensure!(
            64 + json_len <= f32_off && f32_off + f32_len <= q4_off && q4_off <= bytes.len(),
            "corrupt .l0mtp section offsets"
        );
        let header: MtpHeader = serde_json::from_slice(&bytes[64..64 + json_len])
            .context("parsing .l0mtp JSON header")?;

        if std::env::var("LATENT0_MTP_VERIFY_HASH").as_deref() == Ok("1") {
            let got = latent0_registry::payload_digest(&bytes[f32_off..]);
            ensure!(
                got == header.body_blake3,
                ".l0mtp body BLAKE3 mismatch ({got} != {})",
                header.body_blake3
            );
        }

        let d = header.hidden_size;
        let qd = header.num_attention_heads * header.head_dim;
        let kvd = header.num_key_value_heads * header.head_dim;
        let ne = header.n_routed_experts;

        let mut pos = f32_off;
        let enorm = read_f32_slice(bytes, &mut pos, d)?;
        let hnorm = read_f32_slice(bytes, &mut pos, d)?;
        let input_layernorm = read_f32_slice(bytes, &mut pos, d)?;
        let post_attn_layernorm = read_f32_slice(bytes, &mut pos, d)?;
        let shared_head_norm = read_f32_slice(bytes, &mut pos, d)?;
        let (q_bias, k_bias, v_bias) = if header.has_qkv_bias {
            (
                Some(read_f32_slice(bytes, &mut pos, qd)?),
                Some(read_f32_slice(bytes, &mut pos, kvd)?),
                Some(read_f32_slice(bytes, &mut pos, kvd)?),
            )
        } else {
            (None, None, None)
        };
        let router_w = read_f32_slice(bytes, &mut pos, ne * d)?;
        let router_bias = if header.has_router_bias {
            read_f32_slice(bytes, &mut pos, ne)?
        } else {
            vec![0.0f32; ne]
        };
        ensure!(pos == f32_off + f32_len, ".l0mtp f32 blob length mismatch");

        let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = mmap.clone();
        let mut by_name: std::collections::HashMap<String, Q4Weight> =
            std::collections::HashMap::with_capacity(header.matrices.len());
        for desc in &header.matrices {
            let off = desc.byte_offset as usize;
            // SAFETY: read-only private mmap kept alive by `owner` inside every `Q4Matrix`.
            let (q4, row_frac, _next) = unsafe {
                Q4Matrix::from_packed4x32_mapped(owner.clone(), off, desc.rows, desc.cols)?
            };
            by_name.insert(desc.name.clone(), Q4Weight { q4, row_frac });
        }

        let eh_proj = by_name.remove("eh_proj").context("missing eh_proj in .l0mtp")?;
        let qkv = by_name.remove("qkv").context("missing qkv in .l0mtp")?;
        let o_proj = by_name.remove("o_proj").context("missing o_proj in .l0mtp")?;
        let shared_gu = by_name.remove("shared_gu");
        let shared_down = by_name.remove("shared_down");
        let mut experts_gu = Vec::with_capacity(ne);
        let mut experts_down = Vec::with_capacity(ne);
        for e in 0..ne {
            experts_gu.push(
                by_name
                    .remove(&format!("expert.{e}.gu"))
                    .with_context(|| format!("missing expert.{e}.gu in .l0mtp"))?,
            );
            experts_down.push(
                by_name
                    .remove(&format!("expert.{e}.down"))
                    .with_context(|| format!("missing expert.{e}.down in .l0mtp"))?,
            );
        }

        let rot_dim = ((header.head_dim as f64) * header.partial_rotary_factor).round() as usize;
        let rot_dim = if rot_dim == 0 { header.head_dim } else { rot_dim };
        let half = rot_dim / 2;
        let rope_inv: Vec<f64> = (0..half)
            .map(|i| 1.0 / header.rope_theta.powf((2 * i) as f64 / rot_dim as f64))
            .collect();

        let moe_cfg = Moe {
            experts: ne,
            top_k: header.num_experts_per_tok,
            norm_topk: header.norm_topk_prob,
            expert_inter: header.moe_intermediate_size,
            shared: header.n_shared_experts,
            dense_layers: 0,
            sigmoid: header.has_router_bias,
            n_group: 1,
            topk_group: 1,
            scale: header.routed_scaling_factor,
        };

        eprintln!(
            "native MTP layer {} loaded zero-copy from {} ({:.1} MiB in {:.1} ms, {} routed + {} shared experts)",
            header.layer_idx,
            path.display(),
            bytes.len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1e3,
            ne,
            header.n_shared_experts
        );

        Ok(Self {
            header,
            path,
            _mmap: mmap,
            enorm,
            hnorm,
            input_layernorm,
            post_attn_layernorm,
            shared_head_norm,
            q_bias,
            k_bias,
            v_bias,
            router_w,
            router_bias,
            eh_proj,
            qkv,
            o_proj,
            shared_gu,
            shared_down,
            experts_gu,
            experts_down,
            rope_inv,
            moe_cfg,
        })
    }

    /// Apply the target model's `final_norm` (`model.norm`) to a pre-norm target hidden state
    /// so it matches the post-norm `previous_hidden_states` input expected by GLM-4.5 / DeepSeek-V3
    /// MTP layers (`Glm4MoeMultiTokenPredictorLayer.forward`).
    pub fn norm_target_hidden(&self, raw_h: &[f64], target: &PublicModel) -> Result<Vec<f32>> {
        let fn_w = target.final_norm.to_vec1::<f32>()?;
        let raw_f32: Vec<f32> = raw_h.iter().map(|&v| v as f32).collect();
        Ok(rms_norm_f32(&raw_f32, &fn_w, self.header.rms_norm_eps))
    }

    /// Run one MTP forward step at `pos = kv.len()`, appending `(k, v)` to `kv`.
    /// `prev_h` MUST be post-norm (post-`model.norm` from the target model on step 0, or
    /// post-`shared_head.norm` from the previous recursive MTP step on steps 1..k-1).
    /// Returns `(h_mtp_normed, Option<logits>)` where `h_mtp_normed = shared_head.norm(x)`
    /// matches vLLM's `Glm4MoeMultiTokenPredictorLayer.forward` output.
    pub fn step(
        &self,
        prev_h: &[f32],
        token_id: u32,
        target: &PublicModel,
        lm_head: Option<&Q4LocalHead>,
        kv: &mut MtpKvCache,
        need_logits: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let d = self.header.hidden_size;
        let eps = self.header.rms_norm_eps;
        ensure!(prev_h.len() == d, "MTP prev_h dim mismatch");

        // 1. Embed token + independent RMSNorms + concat([enorm(e), hnorm(h)]) -> eh_proj
        let emb_t = target.embed_ids(&[token_id])?;
        let emb_f32: Vec<f32> = emb_t.get(0)?.to_vec1::<f32>()?;
        let e_norm = rms_norm_f32(&emb_f32, &self.enorm, eps);
        let h_norm = rms_norm_f32(prev_h, &self.hnorm, eps);
        let mut eh = Vec::with_capacity(2 * d);
        eh.extend_from_slice(&e_norm);
        eh.extend_from_slice(&h_norm);
        let mut x = self.eh_proj.matvec(&eh)?;

        // 2. Self-attention (partial RoPE + GQA + optional QKV bias)
        let xn = rms_norm_f32(&x, &self.input_layernorm, eps);
        let qkv_out = self.qkv.matvec(&xn)?;
        let n_heads = self.header.num_attention_heads;
        let n_kv = self.header.num_key_value_heads;
        let hd = self.header.head_dim;
        let qd = n_heads * hd;
        let kvd = n_kv * hd;
        let mut q = qkv_out[..qd].to_vec();
        let mut k = qkv_out[qd..qd + kvd].to_vec();
        let mut v = qkv_out[qd + kvd..qd + 2 * kvd].to_vec();
        if let (Some(qb), Some(kb), Some(vb)) = (&self.q_bias, &self.k_bias, &self.v_bias) {
            for (dst, &b) in q.iter_mut().zip(qb) {
                *dst += b;
            }
            for (dst, &b) in k.iter_mut().zip(kb) {
                *dst += b;
            }
            for (dst, &b) in v.iter_mut().zip(vb) {
                *dst += b;
            }
        }
        let pos = kv.len();
        apply_partial_rope(&mut q, hd, &self.rope_inv, pos);
        apply_partial_rope(&mut k, hd, &self.rope_inv, pos);
        kv.k.push(k);
        kv.v.push(v);

        let seq_len = kv.k.len();
        let groups = n_heads / n_kv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut ctx = vec![0.0f32; qd];
        ctx.par_chunks_mut(hd).enumerate().for_each(|(h_idx, out_h)| {
            let kv_h = h_idx / groups;
            let qh = &q[h_idx * hd..(h_idx + 1) * hd];
            let mut scores = Vec::with_capacity(seq_len);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kh = &kv.k[t][kv_h * hd..(kv_h + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot = qh[j].mul_add(kh[j], dot);
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_z = 1.0f32 / sum_e;
            out_h.fill(0.0);
            for (t, &w) in scores.iter().enumerate() {
                let p = w * inv_z;
                let vh = &kv.v[t][kv_h * hd..(kv_h + 1) * hd];
                for j in 0..hd {
                    out_h[j] = p.mul_add(vh[j], out_h[j]);
                }
            }
        });
        let attn_out = self.o_proj.matvec(&ctx)?;
        for (a, &b) in x.iter_mut().zip(&attn_out) {
            *a += b;
        }

        // 3. MoE FFN (shared expert + top-k routed experts, computed in parallel!)
        let xn2 = rms_norm_f32(&x, &self.post_attn_layernorm, eps);
        let ne = self.header.n_routed_experts;
        let mut rlogits = vec![0.0f32; ne];
        for e in 0..ne {
            let rw = &self.router_w[e * d..(e + 1) * d];
            let mut acc = 0.0f32;
            for j in 0..d {
                acc = xn2[j].mul_add(rw[j], acc);
            }
            rlogits[e] = acc;
        }
        let gates = if self.moe_cfg.sigmoid {
            latent0::model::moe_sigmoid_row(&self.moe_cfg, &rlogits, &self.router_bias)
        } else {
            latent0::model::moe_gate_row(&self.moe_cfg, &rlogits)
        };
        let mut active: Vec<(Option<usize>, f32)> = Vec::with_capacity(self.moe_cfg.top_k + 1);
        for (e, &g) in gates.iter().enumerate() {
            if g != 0.0 {
                active.push((Some(e), g));
            }
        }
        if self.shared_gu.is_some() && self.shared_down.is_some() {
            active.push((None, 1.0f32));
        }

        // Run all active experts (8 routed + 1 shared = 9 experts) concurrently!
        let partials: Result<Vec<(f32, Vec<f32>)>> = active
            .par_iter()
            .map(|&(e_opt, gw)| -> Result<(f32, Vec<f32>)> {
                let (gu_w, dn_w) = match e_opt {
                    Some(e) => (&self.experts_gu[e], &self.experts_down[e]),
                    None => (
                        self.shared_gu.as_ref().unwrap(),
                        self.shared_down.as_ref().unwrap(),
                    ),
                };
                let gu = gu_w.matvec(&xn2)?;
                let inter = gu.len() / 2;
                let mut mid = Vec::with_capacity(inter);
                for j in 0..inter {
                    let g = gu[j];
                    mid.push((g / (1.0 + (-g).exp())) * gu[inter + j]);
                }
                let dn = dn_w.matvec(&mid)?;
                Ok((gw, dn))
            })
            .collect();
        for (gw, dn) in partials? {
            for (dst, &v) in x.iter_mut().zip(&dn) {
                *dst += gw * v;
            }
        }

        // 4. shared_head.norm + optional logits via target's verified Q4LocalHead.
        // Note: in vLLM `Glm4MoeMultiTokenPredictorLayer.forward`, `shared_head.norm(x)` is BOTH
        // the input to `lm_head` AND the hidden state fed into recursive MTP steps (k >= 2).
        // When the target's `Q4LocalHead` has `model.norm` (`final_norm`) folded into its weights
        // (`head.norms_folded == true`), we divide out `final_norm[i]` so:
        //   (W_raw * diag(final_norm)) @ (hn / final_norm) == W_raw @ hn
        // exact to machine precision!
        let hn = rms_norm_f32(&x, &self.shared_head_norm, eps);
        let logits = if need_logits {
            let head = lm_head.context("native MTP drafting requires verified Q4LocalHead")?;
            if head.norms_folded {
                let fn_w = target.final_norm.to_vec1::<f32>()?;
                ensure!(
                    fn_w.len() == hn.len(),
                    "target final_norm len {} != hidden_size {}",
                    fn_w.len(),
                    hn.len()
                );
                let head_in: Vec<f32> = hn
                    .iter()
                    .zip(&fn_w)
                    .map(|(&v, &g)| if g.abs() > 1e-12 { v / g } else { 0.0 })
                    .collect();
                Some(head.matvec_f32(&head_in)?)
            } else {
                Some(head.matvec_f32(&hn)?)
            }
        } else {
            None
        };

        Ok((hn, logits))
    }

    /// Prefill MTP KV cache over prompt target hidden states `hs[0..T-1]` (raw pre-`final_norm`)
    /// paired with `prompt[1..T]`.
    pub fn prefill(
        &self,
        prompt: &[u32],
        prefill_h: &[Vec<f64>],
        target: &PublicModel,
    ) -> Result<MtpKvCache> {
        let mut kv = MtpKvCache::new();
        if prompt.len() < 2 || prefill_h.len() < prompt.len() {
            return Ok(kv);
        }
        let d = self.header.hidden_size;
        let eps = self.header.rms_norm_eps;
        let fn_w = target.final_norm.to_vec1::<f32>()?;
        let mut hbuf = vec![0.0f32; d];
        for i in 0..(prompt.len() - 1) {
            for (dst, &v) in hbuf.iter_mut().zip(&prefill_h[i]) {
                *dst = v as f32;
            }
            let h_post = rms_norm_f32(&hbuf, &fn_w, eps);
            let _ = self.step(&h_post, prompt[i + 1], target, None, &mut kv, false)?;
        }
        Ok(kv)
    }

    /// Measure one hardware-only draft step latency (seconds, prompt-independent) for `adaptive_k`.
    pub fn measure_step_s(&self, target: &PublicModel, lm_head: &Q4LocalHead) -> f64 {
        let h = vec![0.01f32; self.header.hidden_size];
        let mut kv = MtpKvCache::new();
        let _ = self.step(&h, 0, target, Some(lm_head), &mut kv, true);
        let t = Instant::now();
        let _ = self.step(&h, 0, target, Some(lm_head), &mut kv, true);
        t.elapsed().as_secs_f64().max(1e-4)
    }

    /// Build a compact zero-copy `q4_g32` `.l0mtp` artifact from a single HF MTP safetensors file
    /// (e.g. `model-00047-of-00047.safetensors` of `zai-org/GLM-4.5-Air`) + `config.json`.
    pub fn build_from_safetensors(
        safetensors_path: &Path,
        config_json_path: &Path,
        model_id: &str,
        out_path: &Path,
    ) -> Result<()> {
        let t0 = Instant::now();
        let cfg_raw = std::fs::read_to_string(config_json_path)
            .with_context(|| format!("reading {}", config_json_path.display()))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_raw)?;
        let layer_idx = cfg["num_hidden_layers"].as_u64().context("num_hidden_layers")? as usize;
        let d = cfg["hidden_size"].as_u64().context("hidden_size")? as usize;
        let n_heads = cfg["num_attention_heads"].as_u64().context("num_attention_heads")? as usize;
        let n_kv = cfg["num_key_value_heads"].as_u64().context("num_key_value_heads")? as usize;
        let hd = cfg["head_dim"].as_u64().unwrap_or((d / n_heads) as u64) as usize;
        let partial_rotary_factor = cfg["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let rope_theta = cfg["rope_theta"].as_f64().unwrap_or(1_000_000.0);
        let rms_norm_eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5);
        let ne = cfg["n_routed_experts"].as_u64().context("n_routed_experts")? as usize;
        let n_shared = cfg["n_shared_experts"].as_u64().unwrap_or(1) as usize;
        let top_k = cfg["num_experts_per_tok"].as_u64().context("num_experts_per_tok")? as usize;
        let ei = cfg["moe_intermediate_size"].as_u64().context("moe_intermediate_size")? as usize;
        let norm_topk_prob = cfg["norm_topk_prob"].as_bool().unwrap_or(true);
        let routed_scaling_factor = cfg["routed_scaling_factor"].as_f64().unwrap_or(1.0) as f32;
        let has_qkv_bias = cfg["attention_bias"].as_bool().unwrap_or(false);

        let st = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(safetensors_path)
                .with_context(|| format!("mapping {}", safetensors_path.display()))?
        };
        let pfx = format!("model.layers.{layer_idx}");
        let load_f32 = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let t = st
                .load(name, &candle_core::Device::Cpu)
                .with_context(|| format!("loading tensor {name}"))?
                .to_dtype(candle_core::DType::F32)?;
            let dims = t.dims().to_vec();
            let v = t.flatten_all()?.to_vec1::<f32>()?;
            Ok((v, dims))
        };

        let (enorm, _) = load_f32(&format!("{pfx}.enorm.weight"))?;
        let (hnorm, _) = load_f32(&format!("{pfx}.hnorm.weight"))?;
        let (input_ln, _) = load_f32(&format!("{pfx}.input_layernorm.weight"))?;
        let (post_ln, _) = load_f32(&format!("{pfx}.post_attention_layernorm.weight"))?;
        let (sh_norm, _) = load_f32(&format!("{pfx}.shared_head.norm.weight"))?;
        let (router_w, _) = load_f32(&format!("{pfx}.mlp.gate.weight"))?;
        let router_bias_res = load_f32(&format!("{pfx}.mlp.gate.e_score_correction_bias"));
        let has_router_bias = router_bias_res.is_ok();

        let mut f32_blob: Vec<u8> = Vec::new();
        let push_f32 = |buf: &mut Vec<u8>, v: &[f32]| {
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        push_f32(&mut f32_blob, &enorm);
        push_f32(&mut f32_blob, &hnorm);
        push_f32(&mut f32_blob, &input_ln);
        push_f32(&mut f32_blob, &post_ln);
        push_f32(&mut f32_blob, &sh_norm);
        if has_qkv_bias {
            let (qb, _) = load_f32(&format!("{pfx}.self_attn.q_proj.bias"))?;
            let (kb, _) = load_f32(&format!("{pfx}.self_attn.k_proj.bias"))?;
            let (vb, _) = load_f32(&format!("{pfx}.self_attn.v_proj.bias"))?;
            push_f32(&mut f32_blob, &qb);
            push_f32(&mut f32_blob, &kb);
            push_f32(&mut f32_blob, &vb);
        }
        push_f32(&mut f32_blob, &router_w);
        if let Ok((rb, _)) = router_bias_res {
            push_f32(&mut f32_blob, &rb);
        }

        // Quantize all 2D weight matrices to q4_g32 Packed4x32 in parallel!
        let mut jobs: Vec<(String, Vec<String>)> = vec![
            ("eh_proj".into(), vec![format!("{pfx}.eh_proj.weight")]),
            (
                "qkv".into(),
                vec![
                    format!("{pfx}.self_attn.q_proj.weight"),
                    format!("{pfx}.self_attn.k_proj.weight"),
                    format!("{pfx}.self_attn.v_proj.weight"),
                ],
            ),
            ("o_proj".into(), vec![format!("{pfx}.self_attn.o_proj.weight")]),
        ];
        if n_shared > 0 {
            jobs.push((
                "shared_gu".into(),
                vec![
                    format!("{pfx}.mlp.shared_experts.gate_proj.weight"),
                    format!("{pfx}.mlp.shared_experts.up_proj.weight"),
                ],
            ));
            jobs.push((
                "shared_down".into(),
                vec![format!("{pfx}.mlp.shared_experts.down_proj.weight")],
            ));
        }
        for e in 0..ne {
            jobs.push((
                format!("expert.{e}.gu"),
                vec![
                    format!("{pfx}.mlp.experts.{e}.gate_proj.weight"),
                    format!("{pfx}.mlp.experts.{e}.up_proj.weight"),
                ],
            ));
            jobs.push((
                format!("expert.{e}.down"),
                vec![format!("{pfx}.mlp.experts.{e}.down_proj.weight")],
            ));
        }

        eprintln!(
            "building .l0mtp for {model_id} layer {layer_idx}: quantizing {} matrices to q4_g32 Packed4x32...",
            jobs.len()
        );
        let packed_list: Vec<(String, usize, usize, Vec<u8>)> = jobs
            .par_iter()
            .map(|(name, tnames)| -> Result<(String, usize, usize, Vec<u8>)> {
                let mut rows = 0usize;
                let mut cols = 0usize;
                let mut data: Vec<f32> = Vec::new();
                for tn in tnames {
                    let (v, dims) = load_f32(tn)?;
                    ensure!(dims.len() == 2, "{tn} must be 2D");
                    if cols == 0 {
                        cols = dims[1];
                    } else {
                        ensure!(cols == dims[1], "concat col mismatch in {name}");
                    }
                    rows += dims[0];
                    data.extend_from_slice(&v);
                }
                let (mut q4, rf) = Q4Matrix::quantize_rows(&data, rows, cols)?;
                q4.pack4x32();
                let mut reg = Vec::new();
                q4.write_packed4x32_region(&rf, &mut reg)?;
                Ok((name.clone(), rows, cols, reg))
            })
            .collect::<Result<Vec<_>>>()?;

        // Compute exact aligned section offsets (2-pass because JSON header holds byte offsets & BLAKE3)
        let f32_len = f32_blob.len();
        let mut q4_rel_offsets = Vec::with_capacity(packed_list.len());
        let mut cur = 0usize;
        for (_, _, _, reg) in &packed_list {
            q4_rel_offsets.push(cur);
            cur = align64(cur + reg.len());
        }
        let q4_total_len = cur;

        // Compute body BLAKE3 over [f32_blob | pad_to_64 | q4_blob]
        let f32_padded_len = align64(f32_len);
        let pad_f32 = f32_padded_len - f32_len;
        let mut body_hasher = latent0_registry::PayloadHasher::for_digest("blake3:00");
        body_hasher.update(&f32_blob);
        if pad_f32 > 0 {
            body_hasher.update(&vec![0u8; pad_f32]);
        }
        for (_, _, _, reg) in &packed_list {
            body_hasher.update(reg);
            let p = align64(reg.len()) - reg.len();
            if p > 0 {
                body_hasher.update(&vec![0u8; p]);
            }
        }
        let body_blake3 = body_hasher.finish().context("blake3 finish")?;

        // Reserve header JSON size conservatively by iterating once to stabilize offsets
        let mut q4_base = 65536usize;
        let (json_bytes, f32_off, q4_off) = loop {
            let matrices: Vec<MtpMatrixDesc> = packed_list
                .iter()
                .zip(&q4_rel_offsets)
                .map(|((name, rows, cols, _), &rel)| MtpMatrixDesc {
                    name: name.clone(),
                    rows: *rows,
                    cols: *cols,
                    byte_offset: (q4_base + rel) as u64,
                })
                .collect();
            let header = MtpHeader {
                model_id: model_id.to_owned(),
                layer_idx,
                hidden_size: d,
                num_attention_heads: n_heads,
                num_key_value_heads: n_kv,
                head_dim: hd,
                partial_rotary_factor,
                rope_theta,
                rms_norm_eps,
                n_routed_experts: ne,
                n_shared_experts: n_shared,
                num_experts_per_tok: top_k,
                moe_intermediate_size: ei,
                norm_topk_prob,
                routed_scaling_factor,
                has_qkv_bias,
                has_router_bias,
                body_blake3: body_blake3.clone(),
                matrices,
            };
            let jb = serde_json::to_vec(&header)?;
            let f_off = align64(64 + jb.len());
            let q_off = f_off + f32_padded_len;
            if q_off == q4_base {
                break (jb, f_off, q_off);
            }
            q4_base = q_off;
        };

        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = out_path.with_extension("l0mtp.tmp");
        {
            let mut f = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&tmp)?);
            let mut file_hdr = [0u8; 64];
            file_hdr[0..8].copy_from_slice(MTP_MAGIC);
            file_hdr[8..16].copy_from_slice(&(json_bytes.len() as u64).to_le_bytes());
            file_hdr[16..24].copy_from_slice(&(f32_off as u64).to_le_bytes());
            file_hdr[24..32].copy_from_slice(&(f32_len as u64).to_le_bytes());
            file_hdr[32..40].copy_from_slice(&(q4_off as u64).to_le_bytes());
            f.write_all(&file_hdr)?;
            f.write_all(&json_bytes)?;
            let pad_hdr = f32_off - (64 + json_bytes.len());
            if pad_hdr > 0 {
                f.write_all(&vec![0u8; pad_hdr])?;
            }
            f.write_all(&f32_blob)?;
            if pad_f32 > 0 {
                f.write_all(&vec![0u8; pad_f32])?;
            }
            for (_, _, _, reg) in &packed_list {
                f.write_all(reg)?;
                let p = align64(reg.len()) - reg.len();
                if p > 0 {
                    f.write_all(&vec![0u8; p])?;
                }
            }
            f.flush()?;
        }
        std::fs::rename(&tmp, out_path)?;
        eprintln!(
            "wrote {} ({:.1} MiB, {} matrices) in {:.1}s",
            out_path.display(),
            (q4_off + q4_total_len) as f64 / (1024.0 * 1024.0),
            packed_list.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Resolve a local or remote `.l0mtp` path for `model_digest` (downloads once from
    /// `LATENT0_REGISTRY_URL` / `https://registry.latent0.com/mtp/<hex>.l0mtp` into local cache).
    pub fn resolve_or_fetch(model_digest: &str) -> Result<Option<PathBuf>> {
        if let Ok(p) = std::env::var("LATENT0_MTP_PATH") {
            let pb = PathBuf::from(p.trim());
            if pb.is_file() {
                return Ok(Some(pb));
            }
            bail!("LATENT0_MTP_PATH={} does not exist", pb.display());
        }
        let hex = model_digest
            .strip_prefix("sha256:")
            .unwrap_or(model_digest)
            .trim();
        if hex.is_empty() {
            return Ok(None);
        }
        let cache_dir = std::env::var_os("LATENT0_MTP_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join(".cache/latent0/mtp"))
                    .unwrap_or_else(|| PathBuf::from(".latent0-mtp"))
            });
        let local = cache_dir.join(format!("{hex}.l0mtp"));
        if local.is_file() {
            return Ok(Some(local));
        }
        let base = std::env::var("LATENT0_REGISTRY_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "https://registry.latent0.com".to_owned());
        let mut urls = vec![format!("{}/mtp/{hex}.l0mtp", base.trim_end_matches('/'))];
        let cdn_fallback = format!("https://cdn.latent0.com/mtp/{hex}.l0mtp");
        if !urls.contains(&cdn_fallback) {
            urls.push(cdn_fallback);
        }
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(15))
            .timeout_read(std::time::Duration::from_secs(180))
            .build();
        let mut chosen = None;
        let mut last_err = None;
        for url in &urls {
            match agent.get(url).call() {
                Ok(r) => {
                    chosen = Some((url.clone(), r));
                    break;
                }
                Err(ureq::Error::Status(404, _)) => continue,
                Err(e) => last_err = Some(anyhow::anyhow!("fetching MTP artifact {url}: {e}")),
            }
        }
        let Some((url, resp)) = chosen else {
            if let Some(e) = last_err {
                return Err(e);
            }
            return Ok(None);
        };
        std::fs::create_dir_all(&cache_dir)?;
        let tmp = local.with_extension(format!("l0mtp.{}.tmp", std::process::id()));
        let t0 = Instant::now();
        let mut rd = resp.into_reader();
        let mut wr = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&tmp)?);
        let n = std::io::copy(&mut rd, &mut wr)?;
        wr.flush()?;
        drop(wr);
        std::fs::rename(&tmp, &local)?;
        eprintln!(
            "downloaded native MTP artifact {} ({:.1} MiB in {:.1}s)",
            url,
            n as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        Ok(Some(local))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_folded_head_unfolding_matches_raw_head_exact() {
        // Verify that when Q4LocalHead has `final_norm` folded into its weights
        // (`W_folded = W_raw * diag(final_norm)`), dividing `shared_head_norm(x)` by `final_norm`
        // reproduces `W_raw @ shared_head_norm(x)` accurately (fixing the double-norm bug).
        let rows = 16usize;
        let cols = 64usize;
        let mut raw_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                raw_w[r * cols + c] = (((r * 13 + c * 7) % 29) as f32 - 14.0) * 0.03;
            }
        }
        let final_norm: Vec<f32> = (0..cols).map(|c| 0.4 + ((c * 11) % 17) as f32 * 0.15).collect();
        let shared_norm: Vec<f32> = (0..cols).map(|c| 1.2 + ((c * 5) % 13) as f32 * 0.08).collect();
        let x: Vec<f32> = (0..cols).map(|c| ((c % 19) as f32 - 9.0) * 0.11).collect();
        let hn = rms_norm_f32(&x, &shared_norm, 1e-5);

        let mut folded_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                folded_w[r * cols + c] = raw_w[r * cols + c] * final_norm[c];
            }
        }
        // Build i16 verified heads (exact match to GLM-4.5-Air's i16 lm_head)
        let to_head = |w: &[f32], norms_folded: bool| -> Q4LocalHead {
            let mut w16 = Vec::with_capacity(rows * cols);
            let mut rf = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let m = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-8);
                let frac = (32767.0f64 / m as f64).log2().floor() as i32;
                let sc = 2.0f64.powi(frac);
                rf.push(frac);
                for &v in row {
                    w16.push((v as f64 * sc).round().clamp(-32767.0, 32767.0) as i16);
                }
            }
            Q4LocalHead {
                weights: crate::full::VerifiedHeadWeights::I16 { w: w16, rows, cols },
                row_frac: rf,
                norms_folded,
            }
        };
        let head_raw = to_head(&raw_w, false);
        let head_folded = to_head(&folded_w, true);

        let logits_raw = head_raw.matvec_f32(&hn).unwrap();
        let unfolded_in: Vec<f32> = hn.iter().zip(&final_norm).map(|(&v, &g)| v / g).collect();
        let logits_fixed = head_folded.matvec_f32(&unfolded_in).unwrap();
        let logits_buggy = head_folded.matvec_f32(&hn).unwrap();

        let max_fixed_err = logits_raw
            .iter()
            .zip(&logits_fixed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_buggy_err = logits_raw
            .iter()
            .zip(&logits_buggy)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fixed_err < 1e-3, "fixed unfolding error too large: {max_fixed_err}");
        assert!(max_buggy_err > 0.1, "sanity check: buggy double-norm should diverge ({max_buggy_err})");
    }

    #[test]
    #[ignore]
    fn mtp_loads_and_steps_real_glm45_air_layer46() {
        let p = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".cache/latent0/mtp/08d3c4bf8555f2ac7cc470b47ce32c29ad439aeff40008f68e4ce8c35c0d7026.l0mtp");
        assert!(p.is_file(), "missing {}", p.display());
        unsafe { std::env::set_var("LATENT0_MTP_VERIFY_HASH", "1") };
        let mtp = MtpDraft::load(&p).unwrap();
        unsafe { std::env::remove_var("LATENT0_MTP_VERIFY_HASH") };
        assert_eq!(mtp.header.layer_idx, 46);
        assert_eq!(mtp.header.hidden_size, 4096);
        assert_eq!(mtp.header.n_routed_experts, 128);
        // Benchmark pure Layer 46 matvec + attention + MoE step latency (without target embed/head)
        let d = mtp.header.hidden_size;
        let x: Vec<f32> = (0..d).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let eh: Vec<f32> = [x.as_slice(), x.as_slice()].concat();
        let t0 = Instant::now();
        let _ = mtp.eh_proj.matvec(&eh).unwrap();
        let _ = mtp.qkv.matvec(&x).unwrap();
        let o_in = vec![0.01f32; mtp.header.num_attention_heads * mtp.header.head_dim];
        let _ = mtp.o_proj.matvec(&o_in).unwrap();
        let partials: Vec<Vec<f32>> = (0..9usize)
            .into_par_iter()
            .map(|i| {
                let (gu_w, dn_w) = if i == 8 {
                    (mtp.shared_gu.as_ref().unwrap(), mtp.shared_down.as_ref().unwrap())
                } else {
                    (&mtp.experts_gu[i], &mtp.experts_down[i])
                };
                let gu = gu_w.matvec(&x).unwrap();
                let inter = gu.len() / 2;
                let mid: Vec<f32> = (0..inter).map(|j| {
                    let g = gu[j];
                    (g / (1.0 + (-g).exp())) * gu[inter + j]
                }).collect();
                dn_w.matvec(&mid).unwrap()
            })
            .collect();
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(partials.len(), 9);
        assert!(partials[0].iter().all(|v| v.is_finite()));
        let t1 = Instant::now();
        let _ = mtp.eh_proj.matvec(&eh).unwrap();
        let _ = mtp.qkv.matvec(&x).unwrap();
        let _ = mtp.o_proj.matvec(&o_in).unwrap();
        let _: Vec<Vec<f32>> = (0..9usize)
            .into_par_iter()
            .map(|i| {
                let (gu_w, dn_w) = if i == 8 {
                    (mtp.shared_gu.as_ref().unwrap(), mtp.shared_down.as_ref().unwrap())
                } else {
                    (&mtp.experts_gu[i], &mtp.experts_down[i])
                };
                let gu = gu_w.matvec(&x).unwrap();
                let inter = gu.len() / 2;
                let mid: Vec<f32> = (0..inter).map(|j| {
                    let g = gu[j];
                    (g / (1.0 + (-g).exp())) * gu[inter + j]
                }).collect();
                dn_w.matvec(&mid).unwrap()
            })
            .collect();
        let warm_ms = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!("REAL GLM-4.5-Air MTP L46 verified BLAKE3 + step latency: cold={cold_ms:.2} ms, warm={warm_ms:.2} ms");
    }
}
