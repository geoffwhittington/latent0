//! The versioned `.latent0` binary payload format.
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! magic        8 bytes  "LATENT0\0"
//! version      u16      = 1
//! header_len   u32      length of the JSON header (<= 64 KiB)
//! header       JSON     non-secret metadata (fixed field order => deterministic)
//! data_len     u64      = rows * cols * 4
//! data         f32 LE   transformed tensor, row-major
//! ```
//!
//! The payload never contains the prompt, token ids, the key, plaintext
//! embeddings, or plaintext outputs. It is NOT cryptographic encryption.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"LATENT0\x00";
pub const VERSION: u16 = 1;
pub const MAX_HEADER: usize = 64 * 1024;
pub const MAX_ROWS: usize = 8192;
pub const MAX_COLS: usize = 16384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PayloadKind {
    /// Transformed input embeddings `[seq, hidden]`.
    TransformedInputEmbeddings,
    /// Transformed final residual stream `[seq, hidden]` (before final norm).
    TransformedFinalHidden,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub kind: PayloadKind,
    pub model_id: String,
    pub transformation: String,
    /// Random non-secret identifier of the key used (mismatch detection only).
    pub key_id: String,
    pub shape: [usize; 2],
    pub dtype: String,
    /// RoPE position of the first row (always 0 for single forward-pass mode).
    pub position_offset: usize,
}

#[derive(Debug, Clone)]
pub struct Payload {
    pub header: Header,
    pub data: Vec<f32>,
}

impl Payload {
    pub fn from_tensor(mut header: Header, t: &Tensor) -> Result<Self> {
        let (r, c) = t.dims2()?;
        header.shape = [r, c];
        header.dtype = "f32".into();
        let data = t.flatten_all()?.to_vec1::<f32>()?;
        let p = Self { header, data };
        p.validate()?;
        Ok(p)
    }

    pub fn tensor(&self) -> Result<Tensor> {
        Ok(Tensor::from_slice(&self.data, (self.header.shape[0], self.header.shape[1]), &Device::Cpu)?)
    }

    pub fn validate(&self) -> Result<()> {
        let [r, c] = self.header.shape;
        ensure!(r >= 1 && r <= MAX_ROWS, "unreasonable sequence length {r}");
        ensure!(c >= 1 && c <= MAX_COLS, "unreasonable hidden size {c}");
        ensure!(self.header.dtype == "f32", "unsupported dtype {}", self.header.dtype);
        ensure!(self.data.len() == r * c, "tensor data does not match shape");
        ensure!(self.data.iter().all(|x| x.is_finite()), "non-finite values in payload");
        ensure!(self.header.model_id.len() < 256 && self.header.transformation.len() < 256, "bad header");
        ensure!(self.header.position_offset == 0, "only position_offset = 0 is supported");
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let header = serde_json::to_vec(&self.header)?;
        ensure!(header.len() <= MAX_HEADER, "header too large");
        let mut out = Vec::with_capacity(8 + 2 + 4 + header.len() + 8 + self.data.len() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&((self.data.len() * 4) as u64).to_le_bytes());
        for x in &self.data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        Ok(out)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 22, "payload too short");
        ensure!(&b[..8] == MAGIC, "not a Latent0 payload (bad magic)");
        let ver = u16::from_le_bytes([b[8], b[9]]);
        ensure!(ver == VERSION, "unsupported payload version {ver}");
        let hl = u32::from_le_bytes(b[10..14].try_into()?) as usize;
        ensure!(hl <= MAX_HEADER && 14 + hl + 8 <= b.len(), "bad header length");
        let header: Header = serde_json::from_slice(&b[14..14 + hl]).context("bad payload header")?;
        let off = 14 + hl;
        let dl = u64::from_le_bytes(b[off..off + 8].try_into()?) as usize;
        let [r, c] = header.shape;
        ensure!(r <= MAX_ROWS && c <= MAX_COLS, "unreasonable tensor size");
        ensure!(dl == r * c * 4, "data length does not match shape");
        ensure!(b.len() == off + 8 + dl, "payload length mismatch (truncated or trailing bytes)");
        let data = b[off + 8..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let p = Self { header, data };
        p.validate()?;
        Ok(p)
    }

    pub fn write(&self, path: &Path) -> Result<usize> {
        let b = self.to_bytes()?;
        std::fs::write(path, &b).with_context(|| format!("writing {}", path.display()))?;
        Ok(b.len())
    }

    pub fn read(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
        if meta.len() > (MAX_ROWS * MAX_COLS * 4 + MAX_HEADER + 64) as u64 {
            bail!("payload file too large");
        }
        Self::from_bytes(&std::fs::read(path)?)
    }
}

// ---------------------------------------------------------------------------
// Anonymous-pipe transfer of the prepared (transformed) decoder stack from the
// trusted preparation process to the untrusted processor child.
// ---------------------------------------------------------------------------

const PIPE_MAGIC: &[u8; 8] = b"L0WTS\x00\x00\x01";

pub fn write_transformer<W: Write>(w: &mut W, t: &crate::model::Transformer) -> Result<()> {
    let cfg = serde_json::to_vec(&t.cfg)?;
    w.write_all(PIPE_MAGIC)?;
    w.write_all(&(cfg.len() as u32).to_le_bytes())?;
    w.write_all(&cfg)?;
    let named = t.named_tensors();
    w.write_all(&(named.len() as u32).to_le_bytes())?;
    let mut buf = Vec::new();
    for (name, tensor) in named {
        w.write_all(&(name.len() as u16).to_le_bytes())?;
        w.write_all(name.as_bytes())?;
        let dims = tensor.dims();
        w.write_all(&[dims.len() as u8])?;
        for d in dims {
            w.write_all(&(*d as u32).to_le_bytes())?;
        }
        let v = tensor.flatten_all()?.to_vec1::<f32>()?;
        buf.clear();
        buf.reserve(v.len() * 4);
        for x in &v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    w.flush()?;
    Ok(())
}

pub fn read_transformer<R: Read>(r: &mut R) -> Result<crate::model::Transformer> {
    use crate::model::{Config, LayerWeights, Transformer};
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    ensure!(&m == PIPE_MAGIC, "bad weight stream");
    let mut u4 = [0u8; 4];
    r.read_exact(&mut u4)?;
    let cl = u32::from_le_bytes(u4) as usize;
    ensure!(cl < MAX_HEADER, "bad config length");
    let mut cb = vec![0u8; cl];
    r.read_exact(&mut cb)?;
    let cfg: Config = serde_json::from_slice(&cb)?;
    cfg.validate()?;
    r.read_exact(&mut u4)?;
    let n = u32::from_le_bytes(u4) as usize;
    ensure!(n == cfg.num_hidden_layers * 9, "unexpected tensor count {n}");
    let mut map = std::collections::HashMap::new();
    for _ in 0..n {
        let mut u2 = [0u8; 2];
        r.read_exact(&mut u2)?;
        let nl = u16::from_le_bytes(u2) as usize;
        let mut nb = vec![0u8; nl];
        r.read_exact(&mut nb)?;
        let name = String::from_utf8(nb)?;
        let mut nd = [0u8; 1];
        r.read_exact(&mut nd)?;
        ensure!(nd[0] >= 1 && nd[0] <= 2, "bad tensor rank");
        let mut dims = Vec::new();
        for _ in 0..nd[0] {
            r.read_exact(&mut u4)?;
            dims.push(u32::from_le_bytes(u4) as usize);
        }
        let count: usize = dims.iter().product();
        ensure!(count <= 64 * 1024 * 1024, "tensor too large");
        let mut bytes = vec![0u8; count * 4];
        r.read_exact(&mut bytes)?;
        let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        map.insert(name, Tensor::from_vec(v, dims, &Device::Cpu)?);
    }
    let mut take = |k: String| map.remove(&k).with_context(|| format!("missing {k}"));
    let mut layers = Vec::new();
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}.");
        layers.push(LayerWeights {
            attn_norm: take(format!("{p}input_layernorm.weight"))?,
            q: take(format!("{p}self_attn.q_proj.weight"))?,
            k: take(format!("{p}self_attn.k_proj.weight"))?,
            v: take(format!("{p}self_attn.v_proj.weight"))?,
            o: take(format!("{p}self_attn.o_proj.weight"))?,
            mlp_norm: take(format!("{p}post_attention_layernorm.weight"))?,
            gate: take(format!("{p}mlp.gate_proj.weight"))?,
            up: take(format!("{p}mlp.up_proj.weight"))?,
            down: take(format!("{p}mlp.down_proj.weight"))?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            // the keyed-transform experiment covers dense models only (no MoE router)
            router: None,
            q_norm: None,
            k_norm: None,
            router_bias: None,
            mla: None,
        });
    }
    Ok(Transformer { cfg, layers })
}
