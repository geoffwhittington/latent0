//! Vision side of a VLM (SmolVLM / Idefics3: SigLIP encoder + pixel-shuffle connector).
//!
//! Runs on the trusted client only: the image never leaves the user's device in any form other
//! than secret shares of the text decoder's input embeddings. The decoder (the large part) runs
//! on untrusted workers exactly like a text model; the 64 image-token embeddings produced here
//! replace the `<image>` placeholder embeddings in the prompt before it is shared.
//!
//! Outsourcing the vision encoder too (its linear maps as Freivalds-checked share products, the
//! LayerNorm / GELU / attention on the client) is possible with the same protocol but is not
//! done here; see docs/PLAN_DAG.md for the per-primitive coverage it would need.

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};

/// Vision tower configuration (Idefics3 `vision_config` + connector).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionCfg {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub inter: usize,
    pub patch: usize,
    pub image: usize,
    pub eps: f64,
    /// connector pixel-shuffle factor
    pub scale_factor: usize,
    /// the `<image>` placeholder token id in the prompt
    pub image_token_id: u32,
}

impl VisionCfg {
    pub fn from_idefics3(v: &serde_json::Value) -> Result<Self> {
        let vc = &v["vision_config"];
        let g = |k: &str| vc[k].as_u64().map(|x| x as usize).with_context(|| format!("vision_config.{k}"));
        let cfg = Self {
            hidden: g("hidden_size")?,
            layers: g("num_hidden_layers")?,
            heads: g("num_attention_heads")?,
            inter: g("intermediate_size")?,
            patch: g("patch_size")?,
            image: g("image_size")?,
            eps: vc["layer_norm_eps"].as_f64().unwrap_or(1e-6),
            scale_factor: v["scale_factor"].as_u64().unwrap_or(4) as usize,
            image_token_id: v["image_token_id"].as_u64().context("image_token_id")? as u32,
        };
        ensure!(cfg.image % cfg.patch == 0 && cfg.hidden % cfg.heads == 0, "bad vision config");
        ensure!((cfg.image / cfg.patch) % cfg.scale_factor == 0, "patch grid not divisible by the shuffle factor");
        ensure!(vc["hidden_act"].as_str().unwrap_or("gelu_pytorch_tanh") == "gelu_pytorch_tanh", "only tanh-GELU vision MLPs are supported");
        Ok(cfg)
    }

    /// Image tokens per image: (grid / scale)^2.
    pub fn image_tokens(&self) -> usize {
        let g = self.image / self.patch / self.scale_factor;
        g * g
    }
}

struct VLayer {
    ln1: (Tensor, Tensor),
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    o: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
    fc1: (Tensor, Tensor),
    fc2: (Tensor, Tensor),
}

pub struct VisionEncoder {
    pub cfg: VisionCfg,
    patch_w: Tensor, // [hidden, 3·p·p]
    patch_b: Tensor,
    pos: Tensor, // [patches, hidden]
    layers: Vec<VLayer>,
    post: (Tensor, Tensor),
    connector: Tensor, // [text hidden, hidden·s²]
}

fn layer_norm(x: &Tensor, (w, b): &(Tensor, Tensor), eps: f64) -> Result<Tensor> {
    let mu = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mu)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(var + eps)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

fn lin((w, b): &(Tensor, Tensor), x: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?)?.broadcast_add(b)?)
}

impl VisionEncoder {
    pub fn load(st: &candle_core::safetensors::MmapedSafetensors, cfg: VisionCfg) -> Result<Self> {
        let dev = Device::Cpu;
        let get = |n: &str| -> Result<Tensor> { Ok(st.load(n, &dev).with_context(|| format!("missing tensor {n}"))?.to_dtype(DType::F32)?) };
        let pair = |p: &str| -> Result<(Tensor, Tensor)> { Ok((get(&format!("{p}.weight"))?, get(&format!("{p}.bias"))?)) };
        let pre = "model.vision_model.";
        let pw = get(&format!("{pre}embeddings.patch_embedding.weight"))?;
        let hidden = cfg.hidden;
        let layers = (0..cfg.layers)
            .map(|i| {
                let l = format!("{pre}encoder.layers.{i}.");
                Ok(VLayer {
                    ln1: pair(&format!("{l}layer_norm1"))?,
                    q: pair(&format!("{l}self_attn.q_proj"))?,
                    k: pair(&format!("{l}self_attn.k_proj"))?,
                    v: pair(&format!("{l}self_attn.v_proj"))?,
                    o: pair(&format!("{l}self_attn.out_proj"))?,
                    ln2: pair(&format!("{l}layer_norm2"))?,
                    fc1: pair(&format!("{l}mlp.fc1"))?,
                    fc2: pair(&format!("{l}mlp.fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_w: pw.reshape((hidden, 3 * cfg.patch * cfg.patch))?,
            patch_b: get(&format!("{pre}embeddings.patch_embedding.bias"))?,
            pos: get(&format!("{pre}embeddings.position_embedding.weight"))?,
            layers,
            post: pair(&format!("{pre}post_layernorm"))?,
            connector: get("model.connector.modality_projection.proj.weight")?,
            cfg,
        })
    }

    /// RGB8 pixels (`w × h`, row-major) → `[image_tokens, text_hidden]` embeddings.
    /// Preprocessing: bilinear resize to `image × image`, rescale to [0,1], normalise with mean 0.5
    /// and std 0.5 (SmolVLM's processor; no tiling: one global image).
    pub fn embed_rgb(&self, rgb: &[u8], w: usize, h: usize) -> Result<Tensor> {
        ensure!(rgb.len() == w * h * 3 && w > 0 && h > 0, "image buffer size");
        let s = self.cfg.image;
        let p = self.cfg.patch;
        let g = s / p;
        // bilinear resize (align-corners false), straight into patch-major layout [patch, c, py, px]
        let px = |x: usize, y: usize, c: usize| rgb[(y * w + x) * 3 + c] as f32;
        let sample = |fx: f32, fy: f32, c: usize| -> f32 {
            let x = (fx.max(0.0)).min((w - 1) as f32);
            let y = (fy.max(0.0)).min((h - 1) as f32);
            let (x0, y0) = (x.floor() as usize, y.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (ax, ay) = (x - x0 as f32, y - y0 as f32);
            let top = px(x0, y0, c) * (1.0 - ax) + px(x1, y0, c) * ax;
            let bot = px(x0, y1, c) * (1.0 - ax) + px(x1, y1, c) * ax;
            top * (1.0 - ay) + bot * ay
        };
        let (sx, sy) = (w as f32 / s as f32, h as f32 / s as f32);
        let mut patches = vec![0f32; g * g * 3 * p * p];
        for gy in 0..g {
            for gx in 0..g {
                let base = (gy * g + gx) * 3 * p * p;
                for c in 0..3 {
                    for py in 0..p {
                        for pxx in 0..p {
                            let (ox, oy) = (gx * p + pxx, gy * p + py);
                            let v = sample((ox as f32 + 0.5) * sx - 0.5, (oy as f32 + 0.5) * sy - 0.5, c) / 255.0;
                            patches[base + c * p * p + py * p + pxx] = (v - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
        let x = Tensor::from_vec(patches, (g * g, 3 * p * p), &Device::Cpu)?;
        let mut x = lin(&(self.patch_w.clone(), self.patch_b.clone()), &x)?.add(&self.pos.narrow(0, 0, g * g)?)?;
        let (n, hd) = (g * g, self.cfg.hidden / self.cfg.heads);
        for l in &self.layers {
            let xn = layer_norm(&x, &l.ln1, self.cfg.eps)?;
            let split = |t: Tensor| -> Result<Tensor> { Ok(t.reshape((n, self.cfg.heads, hd))?.transpose(0, 1)?.contiguous()?) };
            let (q, k, v) = (split(lin(&l.q, &xn)?)?, split(lin(&l.k, &xn)?)?, split(lin(&l.v, &xn)?)?);
            let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (hd as f64).sqrt())?;
            let pr = candle_nn::ops::softmax_last_dim(&scores)?;
            let a = pr.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, self.cfg.hidden))?;
            x = (x + lin(&l.o, &a)?)?;
            let xn = layer_norm(&x, &l.ln2, self.cfg.eps)?;
            x = (x + lin(&l.fc2, &lin(&l.fc1, &xn)?.gelu()?)?)?;
        }
        let x = layer_norm(&x, &self.post, self.cfg.eps)?;
        // Idefics3 pixel shuffle: [g·g, d] → [(g/s)², d·s²]
        let (sf, d) = (self.cfg.scale_factor, self.cfg.hidden);
        let x = x.reshape((g, g / sf, d * sf))?.transpose(0, 1)?.contiguous()?;
        let x = x.reshape((g / sf, g / sf, d * sf * sf))?.transpose(0, 1)?.contiguous()?;
        let x = x.reshape(((g / sf) * (g / sf), d * sf * sf))?;
        Ok(x.matmul(&self.connector.t()?)?)
    }

    /// Decode a PNG or JPEG file's bytes and embed it.
    pub fn embed_image_bytes(&self, bytes: &[u8]) -> Result<Tensor> {
        // bound memory before decoding (dimensions and allocation)
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("image format")?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(256 << 20);
        reader.limits(limits);
        let img = reader.decode().context("decode image (PNG or JPEG)")?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        ensure!(w * h <= 64 << 20, "image too large");
        self.embed_rgb(img.as_raw(), w, h)
    }
}

/// The prompt text for one image (SmolVLM, no tiling): the processor's expansion of `<image>`.
pub fn image_prompt_tokens(cfg: &VisionCfg) -> String {
    format!("<fake_token_around_image><global-img>{}<fake_token_around_image>", "<image>".repeat(cfg.image_tokens()))
}
