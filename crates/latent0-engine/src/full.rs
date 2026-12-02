//! Full-model encrypted inference for SmolLM2-135M with a client-aided CKKS protocol.
//!
//! The SERVER (separate process, public model + public rotation keys only, no
//! secret key) evaluates every weight matrix homomorphically:
//!   per layer: QKV = [W_q; W_k; W_v]·diag(g_attn)  (960x576)
//!              O   = W_o                           (576x576)
//!              GU  = [W_gate; W_up]·diag(g_mlp)   (3072x576)
//!              D   = W_down                        (576x1536)
//!   and the LM head = E·diag(g_final)              (49152x576)
//!
//! The CLIENT (holds the CKKS secret key) decrypts between those products and
//! evaluates, in plaintext on its own machine, everything that is not a weight
//! product: RMSNorm scaling, RoPE, QKᵀ/softmax/PV attention, SiLU⊙, residual
//! additions, and the KV cache. Ciphertexts are always fresh (re-encrypted
//! every round), so no bootstrapping is needed. The server learns only the
//! sequence length and the access pattern (layer/op), never values.

#[cfg(feature = "ckks")]
use crate::engine::{self, Client, Ct, CtMeta, Linear, Server, ct_from_bytes, ct_meta, ct_to_bytes};
use anyhow::{Context, Result, bail, ensure};
use latent0::model::{Config, PublicModel};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    Qkv = 0,
    O = 1,
    Gu = 2,
    Down = 3,
    LmHead = 4,
}

impl Op {
    pub fn name(self) -> &'static str {
        match self {
            Op::Qkv => "qkv",
            Op::O => "o",
            Op::Gu => "gu",
            Op::Down => "down",
            Op::LmHead => "lm_head",
        }
    }
    fn from_u8(v: u8) -> Result<Self> {
        Ok(match v {
            0 => Op::Qkv,
            1 => Op::O,
            2 => Op::Gu,
            3 => Op::Down,
            4 => Op::LmHead,
            _ => bail!("bad op"),
        })
    }
    pub fn shape(self, c: &Config) -> (usize, usize) {
        let (d, qd, kv) = (c.hidden_size, c.q_dim(), c.num_key_value_heads * c.head_dim());
        match self {
            // MLA stage 1: [q_a (or q_proj) | kv_a_with_mqa]; the expansion runs on the client
            Op::Qkv if c.mla.is_some() => {
                let m = c.mla.unwrap();
                (m.q_lora.unwrap_or(c.num_attention_heads * (m.nope + m.rope)) + m.kv_lora + m.rope, d)
            }
            Op::Qkv => (qd + 2 * kv, d),
            Op::O => (d, qd),
            Op::Gu => (2 * c.intermediate_size, d),
            Op::Down => (d, c.intermediate_size),
            Op::LmHead => (c.vocab_size, d),
        }
    }
}

#[cfg(feature = "ckks")]
pub fn all_layouts(c: &Config) -> Vec<poulpy_blas::layouts::BlasMatVecOperandLayout> {
    [Op::Qkv, Op::O, Op::Gu, Op::Down, Op::LmHead]
        .iter()
        .map(|op| {
            let (r, cc) = op.shape(c);
            engine::operand_layout(r, cc, 2)
        })
        .collect()
}

// ------------------------------------------------------------------ framing

fn w_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    Ok(w.write_all(&[v])?)
}
fn w_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn w_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn r_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn r_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn r_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn w_bytes<W: Write>(w: &mut W, b: &[u8]) -> Result<()> {
    w_u64(w, b.len() as u64)?;
    Ok(w.write_all(b)?)
}
fn r_bytes<R: Read>(r: &mut R, max: usize) -> Result<Vec<u8>> {
    let n = r_u64(r)? as usize;
    ensure!(n <= max, "frame too large");
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(v)
}

#[cfg(feature = "ckks")]
/// A batch of per-token ciphertext vectors.
fn w_batch<W: Write>(w: &mut W, batch: &[Vec<Ct>]) -> Result<u64> {
    let mut bytes = 0;
    w_u32(w, batch.len() as u32)?;
    for cts in batch {
        w_u32(w, cts.len() as u32)?;
        for ct in cts {
            let m = ct_meta(ct);
            w_u32(w, m.k as u32)?;
            w_u32(w, m.log_delta as u32)?;
            w_u32(w, m.log_sparsity as u32)?;
            w_u8(w, m.real as u8)?;
            let b = ct_to_bytes(ct)?;
            bytes += b.len() as u64;
            w_bytes(w, &b)?;
        }
    }
    Ok(bytes)
}
#[cfg(feature = "ckks")]
fn r_batch<R: Read>(r: &mut R, module: &poulpy_hal::layouts::Module<engine::BE>) -> Result<Vec<Vec<Ct>>> {
    let n = r_u32(r)? as usize;
    ensure!(n <= 8192, "too many tokens");
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let c = r_u32(r)? as usize;
        ensure!(c <= 64, "too many ciphertexts");
        let mut cts = Vec::with_capacity(c);
        for _ in 0..c {
            let meta = CtMeta {
                k: r_u32(r)? as usize,
                log_delta: r_u32(r)? as usize,
                log_sparsity: r_u32(r)? as usize,
                real: r_u8(r)? != 0,
            };
            let b = r_bytes(r, 4 << 20)?;
            cts.push(ct_from_bytes(module, meta, &b)?);
        }
        out.push(cts);
    }
    Ok(out)
}

// ------------------------------------------------------------------ server

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServerReady {
    pub key_prepare_s: f64,
    pub encode_s: f64,
    pub rss_bytes: u64,
    pub matrices: usize,
}

#[cfg(feature = "ckks")]
fn transpose_free_matrix(t: &candle_core::Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?)
}

/// Build the public operands for one layer (or the LM head when `layer == None`).
#[cfg(feature = "ckks")]
fn encode_layer(server: &Server, public: &PublicModel, layer: Option<usize>) -> Result<Vec<Linear>> {
    let c = &public.transformer.cfg;
    let fold = |w: &candle_core::Tensor, g: &candle_core::Tensor| -> Result<candle_core::Tensor> {
        Ok(w.broadcast_mul(&g.unsqueeze(0)?)?)
    };
    match layer {
        Some(i) => {
            let l = &public.transformer.layers[i];
            let qkv = candle_core::Tensor::cat(&[&l.q, &l.k, &l.v], 0)?;
            let gu = candle_core::Tensor::cat(&[&l.gate, &l.up], 0)?;
            let mats = [
                (Op::Qkv, transpose_free_matrix(&fold(&qkv, &l.attn_norm)?)?),
                (Op::O, transpose_free_matrix(&l.o)?),
                (Op::Gu, transpose_free_matrix(&fold(&gu, &l.mlp_norm)?)?),
                (Op::Down, transpose_free_matrix(&l.down)?),
            ];
            mats.iter()
                .map(|(op, w)| {
                    let (r, cc) = op.shape(c);
                    server.linear(w, r, cc)
                })
                .collect()
        }
        None => {
            let w = transpose_free_matrix(&fold(&public.embed, &public.final_norm)?)?;
            let (r, cc) = Op::LmHead.shape(c);
            Ok(vec![server.linear(&w, r, cc)?])
        }
    }
}

/// `latent0-ckks serve`: the untrusted server. Talks over stdin/stdout.
#[cfg(feature = "ckks")]
pub fn serve() -> Result<()> {
    ensure!(std::env::var_os("LATENT0_CKKS_KEY").is_none(), "server must not be given the secret key path");
    let mut rd = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let mut wr = BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    // 1. public rotation keys
    let mut magic = [0u8; 8];
    rd.read_exact(&mut magic)?;
    ensure!(&magic == b"L0CKKSHI", "bad hello");
    let nk = r_u32(&mut rd)? as usize;
    ensure!(nk <= 4096, "too many keys");
    let mut keys = Vec::with_capacity(nk);
    for _ in 0..nk {
        let p = r_u64(&mut rd)? as i64;
        keys.push((p, r_bytes(&mut rd, 64 << 20)?));
    }
    let t0 = Instant::now();
    let server = Server::new(&keys)?;
    drop(keys);
    let key_prepare_s = t0.elapsed().as_secs_f64();
    eprintln!("[server] {} rotation keys prepared in {key_prepare_s:.1}s, secret key: none; waiting for LOAD", server.keys.atks.len());
    // The server starts with no model: LOAD (tag 2) names a model and a piece of its layers.
    // layers[i] = Some(4 matrices) for held layers, layers[nl] = Some([lm_head]) if held.
    let mut layers: Vec<Option<Vec<Linear>>> = Vec::new();
    let mut nl = 0usize;
    loop {
        let tag = r_u8(&mut rd)?;
        if tag == 0 {
            break;
        }
        if tag == 2 {
            let len = r_u32(&mut rd)? as usize;
            ensure!(len <= 200, "model id too long");
            let mut b = vec![0u8; len];
            rd.read_exact(&mut b)?;
            let model = String::from_utf8(b)?;
            ensure!(!model.contains("..") && model.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c)), "bad model id");
            let (start, end) = (r_u32(&mut rd)? as usize, r_u32(&mut rd)? as usize);
            drop(std::mem::take(&mut layers)); // release the previous piece first
            let t1 = Instant::now();
            let public = latent0::model::load_public_model(&model)?;
            let cfg = public.transformer.cfg.clone();
            nl = cfg.num_hidden_layers;
            ensure!(start < end && end <= nl + 1, "bad piece {start}..{end}");
            for l in all_layouts(&cfg) {
                for p in poulpy_blas::layouts::matvec_pt_galois_elements(poulpy_hal::layouts::CyclotomicOrder::cyclotomic_order(&server.module), &l) {
                    ensure!(server.keys.atks.contains_key(&p), "client did not provide rotation key {p}");
                }
            }
            // encode only this piece's public matrices (parallel over layers)
            let want: Vec<usize> = (start..end).collect();
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
            layers = (0..=nl).map(|_| None).collect();
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::new();
                for chunk in want.chunks(want.len().div_ceil(threads)) {
                    let (server, public) = (&server, &public);
                    let chunk = chunk.to_vec();
                    handles.push(s.spawn(move || -> Result<Vec<(usize, Vec<Linear>)>> {
                        chunk.into_iter().map(|i| Ok((i, encode_layer(server, public, if i < nl { Some(i) } else { None })?))).collect()
                    }));
                }
                for h in handles {
                    for (i, v) in h.join().map_err(|_| anyhow::anyhow!("encoder panicked"))?? {
                        layers[i] = Some(v);
                    }
                }
                Ok(())
            })?;
            drop(public);
            let matrices = want.iter().map(|&i| if i < nl { 4 } else { 1 }).sum();
            let ready = ServerReady { key_prepare_s, encode_s: t1.elapsed().as_secs_f64(), rss_bytes: engine::rss_bytes(), matrices };
            eprintln!(
                "[server] loaded {model} layers {start}..{}{}: {} public matrices encoded in {:.1}s, RSS {:.2} GB",
                end.min(nl),
                if end == nl + 1 { " + LM head" } else { "" },
                ready.matrices,
                ready.encode_s,
                ready.rss_bytes as f64 / 1e9
            );
            w_bytes(&mut wr, &serde_json::to_vec(&ready)?)?;
            wr.flush()?;
            continue;
        }
        ensure!(tag == 1, "bad request");
        let layer = r_u32(&mut rd)? as usize;
        let op = Op::from_u8(r_u8(&mut rd)?)?;
        let batch = r_batch(&mut rd, &server.module)?;
        let lin = match op {
            Op::LmHead => &layers.get(nl).and_then(|x| x.as_ref()).context("LM head not held by this server's piece")?[0],
            _ => &layers.get(layer).and_then(|x| x.as_ref()).context("layer not held by this server's piece")?[op as usize],
        };
        let t = Instant::now();
        // tokens in parallel (each call has its own scratch); the backend also uses rayon inside
        let outs: Vec<Result<Vec<Ct>>> = std::thread::scope(|s| {
            let hs: Vec<_> = batch.into_iter().map(|cts| s.spawn(|| server.apply(lin, cts))).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("panic")))).collect()
        });
        let outs: Vec<Vec<Ct>> = outs.into_iter().collect::<Result<_>>()?;
        let secs = t.elapsed().as_secs_f64();
        w_u64(&mut wr, secs.to_bits())?;
        w_batch(&mut wr, &outs)?;
        wr.flush()?;
    }
    Ok(())
}

// ------------------------------------------------------------------ client

#[derive(Debug, Default, Clone, Serialize)]
pub struct RunStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub rotation_keys: usize,
    pub rotation_key_bytes: u64,
    pub client_keygen_s: f64,
    pub server_ready: ServerReady,
    pub server_compute_s: f64,
    pub client_crypto_s: f64,
    pub client_plain_s: f64,
    pub client_plain_decode_s: f64,
    pub wall_s: f64,
    pub round_trips: usize,
    pub bytes_up: u64,
    pub bytes_down: u64,
    pub prefill_wall_s: f64,
    pub per_generated_token_wall_s: Vec<f64>,
    /// Distributed mode only.
    pub workers: usize,
    pub worker_compute_sum_s: f64,
    pub worker_compute_critical_path_s: f64,
    pub plaintext_ct_products: usize,
    pub rotations: usize,
    pub ciphertext_additions: usize,
    #[cfg(feature = "ckks")]
    pub worker_stats: BTreeMap<String, crate::dist::WorkerStats>,
    pub secret_sharing: Option<crate::ss::SsStats>,
    /// model pieces (layer ranges, nl = LM head) and per-server memory (CKKS sharding)
    pub shard_ranges: Vec<(usize, usize)>,
    pub shard_rss_bytes: Vec<u64>,
    /// layers computed on this trusted client in the last pass (see [`LocalLayers`])
    pub local_layers: usize,
    /// passes that ran some layers locally
    pub local_layer_passes: usize,
    /// Client process own kernel peak RSS (`VmHWM` from `/proc/self/status`, excluding child workers).
    #[serde(default)]
    pub client_vm_hwm_bytes: u64,
    /// Exact wire bytes (up + down) transferred up to the emission of the first generated token
    /// (includes dist_fv preprocessing, prompt DPF-PIR, prefill layers, and first LM head).
    #[serde(default)]
    pub prefill_wire_bytes_up: u64,
    #[serde(default)]
    pub prefill_wire_bytes_down: u64,
}

#[cfg(feature = "ckks")]
struct Remote {
    child: std::process::Child,
    wr: BufWriter<std::process::ChildStdin>,
    rd: BufReader<std::process::ChildStdout>,
}

#[cfg(feature = "ckks")]
/// Distributed transport: a coordinator (no keys) + P isolated worker processes;
/// every weight product is column-partitioned and reduced homomorphically.
pub struct Dist {
    pub coord: crate::dist::Coordinator,
    pub p: usize,
    budgets: HashMap<crate::dist::MatrixId, usize>,
}

enum Transport {
#[cfg(feature = "ckks")]
    /// one or more CKKS servers; server k holds layers ranges[k] (nl = LM head)
    Single(Vec<Remote>, Vec<(usize, usize)>),
#[cfg(feature = "ckks")]
    Dist(Dist),
    Shares(crate::ss::SsBackend),
}

struct CachedLayerNorms {
    attn_norm: Vec<f64>,
    mlp_norm_f64: Vec<f64>,
    mlp_norm_f32: Vec<f32>,
    q_norm: Option<Vec<f64>>,
    k_norm: Option<Vec<f64>>,
    /// Pre-cached contiguous `[experts][hidden_size]` router weights for fast SIMD dot products.
    router_f32: Option<Vec<f32>>,
    router_bias_f32: Option<Vec<f32>>,
}

fn cached_norms_of(public: &PublicModel) -> Vec<CachedLayerNorms> {
    let to_f64 = |t: &candle_core::Tensor| -> Vec<f64> {
        t.to_vec1::<f32>()
            .unwrap_or_default()
            .into_iter()
            .map(f64::from)
            .collect()
    };
    let opt_f64 = |t: &Option<candle_core::Tensor>| -> Option<Vec<f64>> {
        t.as_ref()
            .and_then(|t| t.to_vec1::<f32>().ok())
            .map(|v| v.into_iter().map(f64::from).collect())
    };
    public
        .transformer
        .layers
        .iter()
        .map(|l| {
            let mlp_f32 = l.mlp_norm.to_vec1::<f32>().unwrap_or_default();
            let mlp_f64 = mlp_f32.iter().map(|&v| f64::from(v)).collect();
            let router_f32 = l.router.as_ref().and_then(|r| {
                r.to_dtype(candle_core::DType::F32)
                    .ok()
                    .and_then(|t| t.flatten_all().ok())
                    .and_then(|t| t.to_vec1::<f32>().ok())
            });
            let router_bias_f32 = l.router_bias.as_ref().and_then(|b| {
                b.to_dtype(candle_core::DType::F32)
                    .ok()
                    .and_then(|t| t.to_vec1::<f32>().ok())
            });
            CachedLayerNorms {
                attn_norm: to_f64(&l.attn_norm),
                mlp_norm_f64: mlp_f64,
                mlp_norm_f32: mlp_f32,
                q_norm: opt_f64(&l.q_norm),
                k_norm: opt_f64(&l.k_norm),
                router_f32,
                router_bias_f32,
            }
        })
        .collect()
}

pub struct Session<'a> {
    pub public: &'a PublicModel,
    #[cfg(feature = "ckks")]
    client: Client,
    remote: Transport,
    pub stats: RunStats,
    /// Client-side KV cache (plaintext on the client): [layer][pos] -> (k_rot, v)
    kv: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
    rope_inv: Vec<f64>,
    /// public q|k|v bias per layer (Qwen2), added by the client after reconstruction
    qkv_bias: Vec<Option<Vec<f64>>>,
    /// Pre-cached public per-layer RMSNorm gains (avoids 192 Tensor::to_vec1 allocs/token)
    layer_norms: Vec<CachedLayerNorms>,
    /// Compute the final norm + LM head on the trusted client (public weights it already
    /// holds for tied-embedding models) instead of one more worker round per pass.
    pub local_lm_head: bool,
    /// Attention projections on this trusted client (the hosted API): QKV and O run here in
    /// plaintext, workers compute only the MLP / experts. 2 rounds per layer for every model,
    /// MoE included (4 otherwise), with no product matrices. See [`LocalAttention`].
    local_attn: Option<std::sync::Arc<LocalAttention>>,
    /// Whole layers on this trusted client (see [`LocalLayers`]).
    local_layers: Option<std::sync::Arc<LocalLayers>>,
    /// Tree speculation: for the next pass only, the parent row of each row (None = attaches to
    /// the committed sequence). Positions become `start + depth` and each row attends to the
    /// committed sequence plus its ancestors (see `spec::decode_with_k_and_hidden`).
    pub tree_parents: Option<Vec<Option<usize>>>,
    /// local layers chosen for the current passes (0..=local_layers.k), by measured cost
    local_k: usize,
    /// the choice per pass-width bucket, fixed for the session once made: the pattern of rounds
    /// the workers see never changes within a session (the width itself is visible anyway)
    local_k_session: [Option<usize>; 2],
}

/// Measured costs that decide how many layers run on the trusted client, per model and pass-width
/// bucket (decode-sized ≤ 16 tokens, prefill), shared by every session of this process:
/// `(model, bucket) -> (seconds per remote round EMA, seconds per local layer EMA)`.
static LAYER_COSTS: std::sync::Mutex<Vec<((String, usize), (f64, f64))>> = std::sync::Mutex::new(Vec::new());

fn cost_bucket(n: usize) -> usize {
    usize::from(n > 16)
}

fn cost_update(model: &str, bucket: usize, round_s: Option<f64>, layer_s: Option<f64>) {
    let mut g = LAYER_COSTS.lock().unwrap_or_else(|e| e.into_inner());
    let key = (model.to_owned(), bucket);
    let pos = match g.iter().position(|(k, _)| *k == key) {
        Some(p) => p,
        None => {
            g.push((key, (0.0, 0.0)));
            g.len() - 1
        }
    };
    let e = &mut g[pos].1;
    let ema = |old: f64, v: f64| if old <= 0.0 { v } else { 0.8 * old + 0.2 * v };
    if let Some(v) = round_s.filter(|v| v.is_finite() && *v > 0.0) {
        e.0 = ema(e.0, v);
    }
    if let Some(v) = layer_s.filter(|v| v.is_finite() && *v > 0.0) {
        e.1 = ema(e.1, v);
    }
}

fn cost_get(model: &str, bucket: usize) -> (f64, f64) {
    let g = LAYER_COSTS.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().find(|(k, _)| k.0 == model && k.1 == bucket).map(|(_, c)| *c).unwrap_or((0.0, 0.0))
}

/// Whole transformer layers on the trusted client, in plaintext (public weights; the client
/// already sees the plaintext activations of every layer, since it runs every nonlinearity).
/// Every outsourced layer costs two sequential client↔worker round trips (fused protocol), so a
/// layer is worth outsourcing only when computing it here is slower than those round trips.
/// The first `k` layers are held (memory budget); how many of them run locally is chosen per
/// pass from measured costs ([`LAYER_COSTS`]): local when `layer_s < rounds_per_layer × round_s`,
/// with hysteresis. Workers then see fewer layers (privacy only improves); verification of
/// outsourced layers is unchanged. Dense models only.
pub struct LocalLayers {
    model_id: String,
    pub k: usize,
    stage1_t: Vec<candle_core::Tensor>,
    o_t: Vec<candle_core::Tensor>,
    gu_t: Vec<candle_core::Tensor>,
    down_t: Vec<candle_core::Tensor>,
}

impl LocalLayers {
    /// From `[out, in]` projections of the first `k` layers: attention `(qkv, o)` and MLP
    /// `([gate|up], down)`. RMSNorm gains are folded in.
    pub fn new(public: &PublicModel, attn: Vec<(candle_core::Tensor, candle_core::Tensor)>, mlp: Vec<(candle_core::Tensor, candle_core::Tensor)>) -> Result<Self> {
        let cfg = &public.transformer.cfg;
        ensure!(cfg.moe.is_none() && cfg.mla.is_none(), "local layers: dense, non-MLA models only");
        let k = mlp.len().min(attn.len()).min(cfg.num_hidden_layers);
        let (mut stage1_t, mut o_t, mut gu_t, mut down_t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, ((s1, o), (gu, dn))) in attn.into_iter().zip(mlp).take(k).enumerate() {
            ensure!(s1.dims() == [Op::Qkv.shape(cfg).0, Op::Qkv.shape(cfg).1], "local layer {i}: qkv {:?}", s1.dims());
            ensure!(gu.dims() == [Op::Gu.shape(cfg).0, Op::Gu.shape(cfg).1], "local layer {i}: gate|up {:?}", gu.dims());
            ensure!(dn.dims() == [Op::Down.shape(cfg).0, Op::Down.shape(cfg).1], "local layer {i}: down {:?}", dn.dims());
            let g1 = public.transformer.layers[i].attn_norm.to_dtype(candle_core::DType::F32)?;
            let g2 = public.transformer.layers[i].mlp_norm.to_dtype(candle_core::DType::F32)?;
            stage1_t.push(s1.broadcast_mul(&g1.unsqueeze(0)?)?.t()?.contiguous()?);
            o_t.push(o.t()?.contiguous()?);
            gu_t.push(gu.broadcast_mul(&g2.unsqueeze(0)?)?.t()?.contiguous()?);
            down_t.push(dn.t()?.contiguous()?);
        }
        Ok(Self { model_id: public.model_id.clone(), k, stage1_t, o_t, gu_t, down_t })
    }

    /// From a public model whose layer matrices are loaded (tests, plaintext references).
    pub fn from_loaded(public: &PublicModel, k: usize) -> Result<Self> {
        ensure!(public.weights_loaded, "local layers need the layer matrices");
        let f = |t: &candle_core::Tensor| t.to_dtype(candle_core::DType::F32);
        let mut attn = Vec::new();
        let mut mlp = Vec::new();
        for l in public.transformer.layers.iter().take(k) {
            attn.push((f(&candle_core::Tensor::cat(&[&l.q, &l.k, &l.v], 0)?)?, f(&l.o)?));
            mlp.push((f(&candle_core::Tensor::cat(&[&l.gate, &l.up], 0)?)?, f(&l.down)?));
        }
        Self::new(public, attn, mlp)
    }
}

/// Plaintext attention projections for [`Session::set_local_attention`]: per layer, stage 1
/// (`[q|k|v]`, or MLA `[q_a|kv_a]`) with the input RMSNorm gain folded in, and `o_proj`, both
/// stored transposed (`[in, out]`) for batched row-major products.
pub struct LocalAttention {
    model_id: String,
    stage1_t: Vec<candle_core::Tensor>,
    o_t: Vec<candle_core::Tensor>,
}

impl LocalAttention {
    /// From `[out, in]` projections (`latent0::model::load_attention_projections`).
    pub fn new(public: &PublicModel, projections: Vec<(candle_core::Tensor, candle_core::Tensor)>) -> Result<Self> {
        let cfg = &public.transformer.cfg;
        ensure!(projections.len() == cfg.num_hidden_layers, "local attention: {} layers, model has {}", projections.len(), cfg.num_hidden_layers);
        let (mut stage1_t, mut o_t) = (Vec::new(), Vec::new());
        for (i, (s1, o)) in projections.into_iter().enumerate() {
            let (rows, cols) = Op::Qkv.shape(cfg);
            ensure!(s1.dims() == [rows, cols], "local attention layer {i}: stage 1 {:?} != [{rows}, {cols}]", s1.dims());
            let (orows, ocols) = Op::O.shape(cfg);
            ensure!(o.dims() == [orows, ocols], "local attention layer {i}: o_proj {:?} != [{orows}, {ocols}]", o.dims());
            let g = public.transformer.layers[i].attn_norm.to_dtype(candle_core::DType::F32)?;
            let s1 = s1.broadcast_mul(&g.unsqueeze(0)?)?;
            stage1_t.push(s1.t()?.contiguous()?);
            o_t.push(o.t()?.contiguous()?);
        }
        Ok(Self { model_id: public.model_id.clone(), stage1_t, o_t })
    }

    /// From a public model whose layer matrices are loaded (tests, plaintext references).
    pub fn from_loaded(public: &PublicModel) -> Result<Self> {
        ensure!(public.weights_loaded, "local attention needs the layer matrices");
        let proj = public
            .transformer
            .layers
            .iter()
            .map(|l| -> Result<_> {
                let s1 = match &l.mla {
                    Some(m) => {
                        let q = match &m.q_a { Some(q) => q.clone(), None => m.q_b_f32()? };
                        candle_core::Tensor::cat(&[&q, &m.kv_a], 0)?
                    }
                    None => candle_core::Tensor::cat(&[&l.q, &l.k, &l.v], 0)?,
                };
                Ok((s1.to_dtype(candle_core::DType::F32)?, l.o.to_dtype(candle_core::DType::F32)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(public, proj)
    }

    fn apply(w_t: &candle_core::Tensor, xs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let n = xs.len();
        let cols = w_t.dims()[0];
        let flat: Vec<f32> = xs.iter().flat_map(|x| x.iter().map(|v| *v as f32)).collect();
        ensure!(flat.len() == n * cols, "local attention input width");
        let x = candle_core::Tensor::from_vec(flat, (n, cols), &candle_core::Device::Cpu)?;
        Ok(x.matmul(w_t)?.to_vec2::<f32>()?.into_iter().map(|r| r.into_iter().map(f64::from).collect()).collect())
    }
}

/// Verified weight storage for client-side `lm_head` evaluation (`q4_g32` or `i16`).
pub enum VerifiedHeadWeights {
    Q4(latent0_kernel::Q4Matrix),
    I16 { w: Vec<i16>, rows: usize, cols: usize },
}

/// Cryptographically verified `lm_head` (`q4_g32` or `i16`) cached on the trusted client (assembled
/// from signed registry shards during verifier setup). Enables zero-extra-download local LM-head
/// evaluation on untied large models (saving 1 full WAN round + ~3.5 MB/tok wire per pass) and
/// directly powers client-side native MTP speculative drafting.
pub struct Q4LocalHead {
    pub weights: VerifiedHeadWeights,
    pub row_frac: Vec<i32>,
    pub norms_folded: bool,
}

#[inline(always)]
fn pow2_f32_head(e: i32) -> f32 {
    if (-126..=127).contains(&e) {
        f32::from_bits(((e + 127) as u32) << 23)
    } else {
        2.0f32.powi(e)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_i16_f32_1x4_avx512(ws: [&[i16]; 4], x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let full = (n / 16) * 16;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c < full {
        unsafe {
            let xv = _mm512_loadu_ps(x.as_ptr().add(c));
            let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(ws[0].as_ptr().add(c) as *const __m256i)));
            let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(ws[1].as_ptr().add(c) as *const __m256i)));
            let w2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(ws[2].as_ptr().add(c) as *const __m256i)));
            let w3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(ws[3].as_ptr().add(c) as *const __m256i)));
            a0 = _mm512_fmadd_ps(w0, xv, a0);
            a1 = _mm512_fmadd_ps(w1, xv, a1);
            a2 = _mm512_fmadd_ps(w2, xv, a2);
            a3 = _mm512_fmadd_ps(w3, xv, a3);
        }
        c += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    for r in 0..4 {
        for cc in full..n {
            out[r] += (ws[r][cc] as f32) * x[cc];
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i16_f32_1x4_avx2(ws: [&[i16]; 4], x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let full = (n / 8) * 8;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut c = 0usize;
    while c < full {
        unsafe {
            let xv = _mm256_loadu_ps(x.as_ptr().add(c));
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws[0].as_ptr().add(c) as *const __m128i)));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws[1].as_ptr().add(c) as *const __m128i)));
            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws[2].as_ptr().add(c) as *const __m128i)));
            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws[3].as_ptr().add(c) as *const __m128i)));
            a0 = _mm256_fmadd_ps(w0, xv, a0);
            a1 = _mm256_fmadd_ps(w1, xv, a1);
            a2 = _mm256_fmadd_ps(w2, xv, a2);
            a3 = _mm256_fmadd_ps(w3, xv, a3);
        }
        c += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    let mut out = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    for r in 0..4 {
        for cc in full..n {
            out[r] += (ws[r][cc] as f32) * x[cc];
        }
    }
    out
}

fn matvec_i16_f32_batch(w: &[i16], rows: usize, cols: usize, row_frac: &[i32], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let n = xs.len();
    if n == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    let use_512 = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_512 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    let mut row_major = vec![0.0f32; rows * n];
    row_major
        .par_chunks_mut(64 * n)
        .enumerate()
        .for_each(|(bi, chunk)| {
            let r0 = bi * 64;
            let nr = chunk.len() / n;
            let mut ri = 0usize;
            while ri + 4 <= nr {
                let r = r0 + ri;
                let ws = [
                    &w[r * cols..(r + 1) * cols],
                    &w[(r + 1) * cols..(r + 2) * cols],
                    &w[(r + 2) * cols..(r + 3) * cols],
                    &w[(r + 3) * cols..(r + 4) * cols],
                ];
                let muls = [
                    pow2_f32_head(-row_frac[r]),
                    pow2_f32_head(-row_frac[r + 1]),
                    pow2_f32_head(-row_frac[r + 2]),
                    pow2_f32_head(-row_frac[r + 3]),
                ];
                for (t, x) in xs.iter().enumerate() {
                    let dots = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if use_512 {
                                unsafe { dot_i16_f32_1x4_avx512(ws, x) }
                            } else if use_avx2 {
                                unsafe { dot_i16_f32_1x4_avx2(ws, x) }
                            } else {
                                let mut d = [0.0f32; 4];
                                for rr in 0..4 {
                                    for c in 0..cols {
                                        d[rr] += (ws[rr][c] as f32) * x[c];
                                    }
                                }
                                d
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut d = [0.0f32; 4];
                            for rr in 0..4 {
                                for c in 0..cols {
                                    d[rr] += (ws[rr][c] as f32) * x[c];
                                }
                            }
                            d
                        }
                    };
                    for rr in 0..4 {
                        chunk[(ri + rr) * n + t] = dots[rr] * muls[rr];
                    }
                }
                ri += 4;
            }
            while ri < nr {
                let r = r0 + ri;
                let row = &w[r * cols..(r + 1) * cols];
                let mul = pow2_f32_head(-row_frac[r]);
                for (t, x) in xs.iter().enumerate() {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += (row[c] as f32) * x[c];
                    }
                    chunk[ri * n + t] = acc * mul;
                }
                ri += 1;
            }
        });
    let mut out = vec![vec![0.0f32; rows]; n];
    for r in 0..rows {
        let row = &row_major[r * n..(r + 1) * n];
        for t in 0..n {
            out[t][r] = row[t];
        }
    }
    out
}

impl Q4LocalHead {
    /// Construct from a verified `QMatrix` (`q4_g32` or `i16`), consuming its weight storage.
    pub fn from_qmatrix(qm: &mut latent0_kernel::QMatrix, norms_folded: bool) -> Option<Self> {
        let row_frac = qm.row_frac.take()?;
        if let Some(mut q4) = qm.q4.take() {
            q4.pack4x32();
            return Some(Self {
                weights: VerifiedHeadWeights::Q4(q4),
                row_frac,
                norms_folded,
            });
        }
        if !qm.w16.is_empty() && qm.w16.len() == qm.rows * qm.cols {
            let w: Vec<i16> = match std::mem::take(&mut qm.w16) {
                latent0_kernel::W16::Owned(v) => v,
                other => other.to_vec(),
            };
            return Some(Self {
                weights: VerifiedHeadWeights::I16 {
                    w,
                    rows: qm.rows,
                    cols: qm.cols,
                },
                row_frac,
                norms_folded,
            });
        }
        None
    }

    pub fn dims(&self) -> (usize, usize) {
        match &self.weights {
            VerifiedHeadWeights::Q4(q4) => (q4.rows, q4.cols),
            VerifiedHeadWeights::I16 { rows, cols, .. } => (*rows, *cols),
        }
    }

    pub fn dtype_name(&self) -> &'static str {
        match &self.weights {
            VerifiedHeadWeights::Q4(_) => "q4_g32",
            VerifiedHeadWeights::I16 { .. } => "i16",
        }
    }

    /// Raw `W · x` for already-normalized hidden vector(s) (used by MTP `shared_head`).
    pub fn matvec_f32(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = self.matvec_f32_batch(&[x])?;
        Ok(out.remove(0))
    }

    pub fn matvec_f32_batch(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        match &self.weights {
            VerifiedHeadWeights::Q4(q4) => q4.matvec_f32_batch(&self.row_frac, xs),
            VerifiedHeadWeights::I16 { w, rows, cols } => {
                Ok(matvec_i16_f32_batch(w, *rows, *cols, &self.row_frac, xs))
            }
        }
    }

    /// Evaluate `lm_head(RMSNorm(h))` for a batch of plaintext hidden states `hs` (f32 inputs).
    pub fn logits_f32_batch(&self, final_norm: &[f32], eps: f64, hs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let mut normed: Vec<Vec<f32>> = Vec::with_capacity(hs.len());
        for h in hs {
            let mut ss = 0.0f64;
            for &v in *h {
                let vf = v as f64;
                ss += vf * vf;
            }
            let inv_rms = (1.0 / ((ss / h.len() as f64) + eps).sqrt()) as f32;
            let row: Vec<f32> = if self.norms_folded {
                h.iter().map(|&v| v * inv_rms).collect()
            } else {
                h.iter().zip(final_norm).map(|(&v, &g)| v * inv_rms * g).collect()
            };
            normed.push(row);
        }
        let refs: Vec<&[f32]> = normed.iter().map(|v| v.as_slice()).collect();
        self.matvec_f32_batch(&refs)
    }
}

static VERIFIED_Q4_LM_HEADS: std::sync::Mutex<Vec<(String, std::sync::Arc<Q4LocalHead>)>> =
    std::sync::Mutex::new(Vec::new());

pub fn register_verified_q4_lm_head(model_id: &str, head: std::sync::Arc<Q4LocalHead>) {
    let mut g = VERIFIED_Q4_LM_HEADS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, slot)) = g.iter_mut().find(|(m, _)| m == model_id) {
        *slot = head;
    } else {
        g.push((model_id.to_owned(), head));
    }
}

pub fn get_verified_q4_lm_head(model_id: &str) -> Option<std::sync::Arc<Q4LocalHead>> {
    let g = VERIFIED_Q4_LM_HEADS.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().find(|(m, _)| m == model_id).map(|(_, h)| h.clone())
}

/// Client can run the LM head itself: either tied f32 embedding table OR verified `q4_g32` head.
pub fn local_lm_head_possible(public: &PublicModel) -> bool {
    let tied_f32 = public.lm_head_is_embed
        && public.lm_head.is_none()
        && public.embed.dtype() == candle_core::DType::F32
        && public.embed.dim(1).ok() == Some(public.transformer.cfg.hidden_size);
    tied_f32 || get_verified_q4_lm_head(&public.model_id).is_some()
}

/// Plaintext final RMSNorm + LM head on the client (the client's own data; nothing is sent).
pub fn local_logits(public: &PublicModel, hs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    if let Some(q4_head) = get_verified_q4_lm_head(&public.model_id) {
        let eps = public.transformer.cfg.rms_norm_eps;
        let gn = public.final_norm.to_vec1::<f32>()?;
        let hs_f32: Vec<Vec<f32>> = hs
            .iter()
            .map(|h| h.iter().map(|&v| v as f32).collect())
            .collect();
        let refs: Vec<&[f32]> = hs_f32.iter().map(|v| v.as_slice()).collect();
        let lg = q4_head.logits_f32_batch(&gn, eps, &refs)?;
        return Ok(lg
            .into_iter()
            .map(|r| r.into_iter().map(f64::from).collect())
            .collect());
    }
    ensure!(local_lm_head_possible(public), "local LM head needs tied f32 embeddings or verified q4_g32 head");
    let d = public.transformer.cfg.hidden_size;
    let flat: Vec<f32> = hs.iter().flat_map(|h| h.iter().map(|v| *v as f32)).collect();
    let t = candle_core::Tensor::from_vec(flat, (hs.len(), d), &candle_core::Device::Cpu)?;
    let lg = public.logits_from_hidden(&t)?.to_vec2::<f32>()?;
    Ok(lg.into_iter().map(|r| r.into_iter().map(f64::from).collect()).collect())
}

fn qkv_bias_of(public: &PublicModel) -> Vec<Option<Vec<f64>>> {
    let v = |t: &Option<candle_core::Tensor>| t.as_ref().and_then(|t| t.to_vec1::<f32>().ok());
    public
        .transformer
        .layers
        .iter()
        .map(|l| match (v(&l.q_bias), v(&l.k_bias), v(&l.v_bias)) {
            (None, None, None) => None,
            (q, k, vv) => {
                let cfg = &public.transformer.cfg;
                let kvd = cfg.num_key_value_heads * cfg.head_dim();
                let mut b = q.unwrap_or_else(|| vec![0.0; cfg.q_dim()]);
                b.extend(k.unwrap_or_else(|| vec![0.0; kvd]));
                b.extend(vv.unwrap_or_else(|| vec![0.0; kvd]));
                Some(b.into_iter().map(f64::from).collect())
            }
        })
        .collect()
}

/// Compute per-token MoE router gate weights `[batch][num_experts]` using the model's exact
/// routing configuration (top-k, softmax/sigmoid, `norm_topk`, router bias, group routing, scale).
/// Uses pre-cached contiguous `router_f32` weights with 4-row unrolled FMA dot products instead
/// of per-layer `candle_core::Tensor::matmul` (~20x faster on CPU).
fn moe_route_batch(public: &PublicModel, layer: usize, norms: &CachedLayerNorms, xs_raw: &[Vec<f64>]) -> Result<Vec<Vec<f32>>> {
    let cfg = &public.transformer.cfg;
    let moe = cfg.moe.context("moe_route_batch: not an MoE model")?;
    let d = cfg.hidden_size;
    let ne = moe.experts;
    let mlp_norm_f32 = &norms.mlp_norm_f32;
    if let Some(router_w) = norms.router_f32.as_deref().filter(|w| w.len() == ne * d) {
        let mut xbuf = vec![0.0f32; d];
        let mut logits = vec![0.0f32; ne];
        let zero_bias;
        let bias: &[f32] = if moe.sigmoid {
            match norms.router_bias_f32.as_deref() {
                Some(b) => b,
                None => {
                    zero_bias = vec![0.0f32; ne];
                    &zero_bias
                }
            }
        } else {
            &[]
        };
        let mut out = Vec::with_capacity(xs_raw.len());
        for xn in xs_raw {
            for ((dst, &a), &b) in xbuf.iter_mut().zip(xn.iter()).zip(mlp_norm_f32.iter()) {
                *dst = (a as f32) * b;
            }
            let mut e = 0usize;
            while e + 4 <= ne {
                let r0 = &router_w[e * d..(e + 1) * d];
                let r1 = &router_w[(e + 1) * d..(e + 2) * d];
                let r2 = &router_w[(e + 2) * d..(e + 3) * d];
                let r3 = &router_w[(e + 3) * d..(e + 4) * d];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..d {
                    let xv = xbuf[k];
                    s0 = xv.mul_add(r0[k], s0);
                    s1 = xv.mul_add(r1[k], s1);
                    s2 = xv.mul_add(r2[k], s2);
                    s3 = xv.mul_add(r3[k], s3);
                }
                logits[e] = s0;
                logits[e + 1] = s1;
                logits[e + 2] = s2;
                logits[e + 3] = s3;
                e += 4;
            }
            while e < ne {
                let r = &router_w[e * d..(e + 1) * d];
                let mut s = 0.0f32;
                for k in 0..d {
                    s = xbuf[k].mul_add(r[k], s);
                }
                logits[e] = s;
                e += 1;
            }
            if moe.sigmoid {
                out.push(latent0::model::moe_sigmoid_row(&moe, &logits, bias));
            } else {
                out.push(latent0::model::moe_gate_row(&moe, &logits));
            }
        }
        return Ok(out);
    }
    let router = public.transformer.layers[layer]
        .router
        .as_ref()
        .context("moe_route_batch: dense layer has no router")?;
    let mut flat = Vec::with_capacity(xs_raw.len() * d);
    for xn in xs_raw {
        for (&a, &b) in xn.iter().zip(mlp_norm_f32) {
            flat.push((a as f32) * b);
        }
    }
    let xt = candle_core::Tensor::from_vec(flat, (xs_raw.len(), d), &candle_core::Device::Cpu)?;
    latent0::model::moe_gates_b(&moe, router, public.transformer.layers[layer].router_bias.as_ref(), &xt)
}

/// MoE option B on the client: scale every expert's activations by its gate (top-k softmax of
/// the router on the normalised residual; 0 for unselected experts, so their down-projection
/// inputs are shares of zero and the workers never learn which experts were chosen).
/// `xn` = residual / rms (without the norm gain), `m` = the [E·I] activations.
fn moe_gate_acts(public: &PublicModel, layer: usize, xn: &[f64], m: &mut [f64]) -> Result<()> {
    let cfg = &public.transformer.cfg;
    let (Some(moe), Some(router)) = (cfg.moe, public.transformer.layers[layer].router.as_ref()) else { return Ok(()) };
    let g = &public.transformer.layers[layer].mlp_norm;
    let gain = g.to_vec1::<f32>()?;
    let x: Vec<f32> = xn.iter().zip(&gain).map(|(a, b)| (*a as f32) * b).collect();
    let xt = candle_core::Tensor::from_vec(x, (1, cfg.hidden_size), &candle_core::Device::Cpu)?;
    let gates = latent0::model::moe_gates_b(&moe, router, public.transformer.layers[layer].router_bias.as_ref(), &xt)?;
    // routed experts get their gates; shared experts and zero padding keep 1
    for (c, w) in latent0::model::moe_gate_columns(&moe, m.len(), &gates[0]).into_iter().enumerate() {
        m[c] *= w as f64;
    }
    Ok(())
}

/// RoPE inverse frequencies over the rotated dims of a head (all of it, or the partial part).
fn rope_inv_for(cfg: &latent0::model::Config) -> Vec<f64> {
    cfg.rope_inv()
}

fn rms(v: &[f64], eps: f64) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + eps).sqrt()
}

impl<'a> Session<'a> {
#[cfg(feature = "ckks")]
    pub fn start(public: &'a PublicModel, seed: [u8; 32]) -> Result<Self> {
        let cfg = &public.transformer.cfg;
        let mut stats = RunStats::default();
        let t = Instant::now();
        let mut client = Client::new(seed);
        let elements = engine::galois_elements(&all_layouts(cfg));
        let keys = client.rotation_keys(&elements)?;
        stats.client_keygen_s = t.elapsed().as_secs_f64();
        stats.rotation_keys = keys.len();
        stats.rotation_key_bytes = keys.iter().map(|k| k.1.len() as u64).sum();
        // The servers: separate processes with a cleared environment (no key path). With
        // $LATENT0_SHARDS = S the model is split into S pieces, one per server; every
        // server gets the same PUBLIC rotation keys and is then told which piece to load.
        let ranges = crate::shard::plan_ranges(cfg, crate::shard::shards_env())?;
        let exe = crate::dist::worker_exe()?;
        let mut servers = Vec::new();
        for _ in 0..ranges.len() {
            let mut cmd = Command::new(&exe);
            cmd.arg("serve").env_clear();
            for k in ["HOME", "HF_HOME", "HF_HUB_CACHE", "PATH", "RAYON_NUM_THREADS"] {
                if let Some(v) = std::env::var_os(k) {
                    cmd.env(k, v);
                }
            }
            let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
            let mut wr = BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap());
            let rd = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
            wr.write_all(b"L0CKKSHI")?;
            w_u32(&mut wr, keys.len() as u32)?;
            for (p, b) in &keys {
                w_u64(&mut wr, *p as u64)?;
                w_bytes(&mut wr, b)?;
            }
            wr.flush()?;
            stats.bytes_up += stats.rotation_key_bytes;
            servers.push(Remote { child, wr, rd });
        }
        let hd = cfg.head_dim();
        let rope_inv = rope_inv_for(cfg);
        Self {
            public,
            client,
            remote: Transport::Single(servers, Vec::new()),
            stats,
            kv: vec![Vec::new(); cfg.num_hidden_layers],
            rope_inv,
            qkv_bias: qkv_bias_of(public),
            layer_norms: cached_norms_of(public),
            local_lm_head: false,
            local_attn: None,
            local_layers: None,
            tree_parents: None,
            local_k: 0,
            local_k_session: [None, None],
        }
        .loaded(&ranges)
    }

    fn loaded(mut self, ranges: &[(usize, usize)]) -> Result<Self> {
        self.load_pieces(ranges)?;
        Ok(self)
    }

    /// Tell the workers which piece of the model each one holds (initially, or later to
    /// move pieces around). Works for the CKKS servers and the secret-sharing parties.
    pub fn load_pieces(&mut self, ranges: &[(usize, usize)]) -> Result<()> {
        let nl = self.public.transformer.cfg.num_hidden_layers;
        crate::shard::validate(ranges, nl)?;
        match &mut self.remote {
#[cfg(feature = "ckks")]
            Transport::Single(servers, cur) => {
                ensure!(ranges.len() == servers.len(), "this session has {} servers", servers.len());
                let model = crate::model_id();
                for (srv, &(a, e)) in servers.iter_mut().zip(ranges) {
                    w_u8(&mut srv.wr, 2)?;
                    w_u32(&mut srv.wr, model.len() as u32)?;
                    srv.wr.write_all(model.as_bytes())?;
                    w_u32(&mut srv.wr, a as u32)?;
                    w_u32(&mut srv.wr, e as u32)?;
                    srv.wr.flush()?;
                }
                // servers encode in parallel; collect their reports
                let mut agg = ServerReady::default();
                let mut rss = Vec::new();
                for srv in servers.iter_mut() {
                    let r: ServerReady = serde_json::from_slice(&r_bytes(&mut srv.rd, 1 << 20).context("server failed to load its piece")?)?;
                    agg.key_prepare_s = agg.key_prepare_s.max(r.key_prepare_s);
                    agg.encode_s = agg.encode_s.max(r.encode_s);
                    agg.rss_bytes += r.rss_bytes;
                    agg.matrices += r.matrices;
                    rss.push(r.rss_bytes);
                }
                *cur = ranges.to_vec();
                self.stats.server_ready = agg;
                self.stats.shard_ranges = ranges.to_vec();
                self.stats.shard_rss_bytes = rss;
                Ok(())
            }
            Transport::Shares(ss) => {
                ss.load_pieces(ranges)?;
                self.stats.shard_ranges = ranges.to_vec();
                Ok(())
            }
#[cfg(feature = "ckks")]
            Transport::Dist(_) => bail!("the column-partitioned transport loads matrices on demand"),
        }
    }

#[cfg(feature = "ckks")]
    /// Distributed variant: `p` column partitions per product, `p` worker processes.
    pub fn start_distributed(public: &'a PublicModel, seed: [u8; 32], p: usize, threads_per_worker: usize, latency: std::time::Duration, cache_mb: usize) -> Result<Self> {
        use crate::dist::{self, Coordinator, MatrixId};
        let cfg = &public.transformer.cfg;
        let mut stats = RunStats { workers: p, ..Default::default() };
        let t = Instant::now();
        let mut client = Client::new(seed);
        let mut elements = std::collections::BTreeSet::new();
        for op in [Op::Qkv, Op::O, Op::Gu, Op::Down, Op::LmHead] {
            let (rows, cols) = op.shape(cfg);
            for r in dist::partition_ranges(cols, p) {
                elements.extend(dist::galois_for(rows, r));
            }
        }
        let elements: Vec<i64> = elements.into_iter().collect();
        let keys = client.rotation_keys(&elements)?;
        stats.client_keygen_s = t.elapsed().as_secs_f64();
        stats.rotation_keys = keys.len();
        stats.rotation_key_bytes = keys.iter().map(|k| k.1.len() as u64).sum();
        let sock = std::env::temp_dir().join(format!("latent0-coord-{}.sock", std::process::id()));
        let coord = Coordinator::start(&sock, latency, std::time::Duration::from_secs(1800), None)?;
        coord.add_keys(&keys);
        coord.spawn_local(p, threads_per_worker, &HashMap::new(), cache_mb)?;
        coord.wait_for_workers(p, std::time::Duration::from_secs(60))?;
        let mut budgets = HashMap::new();
        for layer in 0..cfg.num_hidden_layers {
            for op in [Op::Qkv, Op::O, Op::Gu, Op::Down] {
                let id = MatrixId { layer, op: op.name().into() };
                let (w, _, _) = dist::matrix(public, &id)?;
                budgets.insert(id, dist::log_budget(&w));
            }
        }
        let id = MatrixId { layer: 0, op: "lm_head".into() };
        let (w, _, _) = dist::matrix(public, &id)?;
        budgets.insert(id, dist::log_budget(&w));
        let hd = cfg.head_dim();
        let rope_inv = rope_inv_for(cfg);
        Ok(Self {
            public,
            client,
            remote: Transport::Dist(Dist { coord, p, budgets }),
            stats,
            kv: vec![Vec::new(); cfg.num_hidden_layers],
            rope_inv,
            qkv_bias: qkv_bias_of(public),
            layer_norms: cached_norms_of(public),
            local_lm_head: false,
            local_attn: None,
            local_layers: None,
            tree_parents: None,
            local_k: 0,
            local_k_session: [None, None],
        })
    }

    /// Experiment 5: additive secret sharing over `n` isolated party processes (no CKKS).
    pub fn start_shares(public: &'a PublicModel, n: usize, mac: bool, latency: std::time::Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        Self::start_shares_with(public, n, mac, false, latency, malicious, threads)
    }

    pub fn start_shares_with(public: &'a PublicModel, n: usize, mac: bool, freivalds: bool, latency: std::time::Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        Self::start_shares_full(public, n, None, mac, freivalds, latency, malicious, threads)
    }

    /// Starts the secret-sharing inference session from typed client configuration,
    /// including pinned remote WebSocket worker endpoints when configured.
    pub fn start_shares_configured(
        public: &'a PublicModel,
        config: latent0_client::SessionConfig,
    ) -> Result<Self> {
        let cfg = &public.transformer.cfg;
        let workers = config.parties;
        let ss = crate::ss::SsBackend::start_configured(public, config)?;
        let rope_inv = rope_inv_for(cfg);
        #[cfg(feature = "ckks")]
        let mut seed = [0u8; 32];
        #[cfg(feature = "ckks")]
        rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
        Ok(Self {
            public,
            #[cfg(feature = "ckks")]
            client: Client::new(seed),
            remote: Transport::Shares(ss),
            stats: RunStats {
                workers,
                ..Default::default()
            },
            kv: vec![Vec::new(); cfg.num_hidden_layers],
            rope_inv,
            qkv_bias: qkv_bias_of(public),
            layer_norms: cached_norms_of(public),
            local_lm_head: false,
            local_attn: None,
            local_layers: None,
            tree_parents: None,
            local_k: 0,
            local_k_session: [None, None],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_shares_full(public: &'a PublicModel, n: usize, threshold: Option<usize>, mac: bool, freivalds: bool, latency: std::time::Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        let cfg = &public.transformer.cfg;
        let ss = crate::ss::SsBackend::start_full(public, n, threshold, mac, freivalds, latency, malicious, threads)?;
        let rope_inv = rope_inv_for(cfg);
        #[cfg(feature = "ckks")]
        let mut seed = [0u8; 32];
        #[cfg(feature = "ckks")]
        rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
        Ok(Self {
            public,
            #[cfg(feature = "ckks")]
            client: Client::new(seed), // unused in this mode (no CKKS)
            remote: Transport::Shares(ss),
            stats: RunStats { workers: n, ..Default::default() },
            kv: vec![Vec::new(); cfg.num_hidden_layers],
            rope_inv,
            qkv_bias: qkv_bias_of(public),
            layer_norms: cached_norms_of(public),
            local_lm_head: false,
            local_attn: None,
            local_layers: None,
            tree_parents: None,
            local_k: 0,
            local_k_session: [None, None],
        })
    }

    /// One encrypted round trip: encrypt inputs, server applies the public matrix, decrypt outputs.
    fn remote(&mut self, layer: usize, op: Op, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let (rows, _) = op.shape(&self.public.transformer.cfg);
        if let Transport::Shares(ss) = &mut self.remote {
            let nl = self.public.transformer.cfg.num_hidden_layers;
            let (l, o) = if op == Op::LmHead { (nl, 0) } else { (layer, op as usize) };
            let t = Instant::now();
            let r = ss.apply(l, o, rows, inputs);
            let dt = t.elapsed().as_secs_f64();
            self.stats.server_compute_s += dt;
            self.stats.round_trips += 1;
            if r.is_ok() && op != Op::LmHead {
                cost_update(&self.public.model_id, cost_bucket(inputs.len()), Some(dt), None);
            }
            return r;
        }
        #[cfg(feature = "ckks")]
        return self.remote_ckks(layer, op, rows, inputs);
        #[cfg(not(feature = "ckks"))]
        {
            let _ = (layer, rows);
            bail!("this build has no CKKS transport (enable the `ckks` feature)")
        }
    }

    fn remote_sparse(
        &mut self,
        layer: usize,
        op: Op,
        inputs: &[Vec<f64>],
        sparse: &crate::ss::SparseRound,
    ) -> Result<Vec<Vec<f64>>> {
        let (rows, _) = op.shape(&self.public.transformer.cfg);
        let Transport::Shares(ss) = &mut self.remote else {
            bail!("sparse MoE execution requires the secret-sharing transport");
        };
        let t = Instant::now();
        let r = ss.apply_sparse(layer, op as usize, rows, inputs, sparse);
        self.stats.server_compute_s += t.elapsed().as_secs_f64();
        self.stats.round_trips += 1;
        r
    }

    fn sparse_moe_layer(&self, layer: usize) -> bool {
        let cfg = &self.public.transformer.cfg;
        if cfg.moe.is_none() || self.public.transformer.layers[layer].router.is_none() {
            return false;
        }
        match &self.remote {
            Transport::Shares(ss) => match ss.moe_routing() {
                latent0_client::MoeRoutingMode::DenseStrict => false,
                latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers } => {
                    layer >= dense_prefix_layers
                }
            },
            _ => false,
        }
    }

    #[cfg(feature = "ckks")]
    fn remote_ckks(&mut self, layer: usize, op: Op, rows: usize, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if let Transport::Dist(d) = &self.remote {
            let id = crate::dist::MatrixId { layer: if op == Op::LmHead { 0 } else { layer }, op: op.name().into() };
            let t = Instant::now();
            let pin = crate::dist::encrypt_partitioned(&mut self.client, inputs, d.p)?;
            self.stats.client_crypto_s += t.elapsed().as_secs_f64();
            let (out, rep) = crate::dist::distributed_matvec(&d.coord, &id, rows, d.budgets[&id], &pin, false)?;
            self.stats.server_compute_s += rep.wall_s;
            self.stats.worker_compute_sum_s += rep.sum_worker_compute_s + rep.reduce_compute_s;
            self.stats.worker_compute_critical_path_s += rep.max_worker_compute_s + rep.reduce_compute_s;
            self.stats.bytes_up += rep.bytes_to_workers;
            self.stats.bytes_down += rep.bytes_from_workers;
            self.stats.plaintext_ct_products += rep.plaintext_ct_products;
            self.stats.rotations += rep.rotations;
            self.stats.ciphertext_additions += rep.ciphertext_additions;
            self.stats.round_trips += 1;
            let t = Instant::now();
            let ys = crate::dist::decrypt_batch(&mut self.client, &out, rows);
            self.stats.client_crypto_s += t.elapsed().as_secs_f64();
            return ys;
        }
        let Transport::Single(servers, ranges) = &mut self.remote else { unreachable!() };
        let nl = self.public.transformer.cfg.num_hidden_layers;
        let remote = &mut servers[crate::shard::shard_of(ranges, if op == Op::LmHead { nl } else { layer })];
        let t = Instant::now();
        let batch: Vec<Vec<Ct>> = inputs.iter().map(|x| self.client.encrypt(x)).collect::<Result<_>>()?;
        self.stats.client_crypto_s += t.elapsed().as_secs_f64();
        w_u8(&mut remote.wr, 1)?;
        w_u32(&mut remote.wr, layer as u32)?;
        w_u8(&mut remote.wr, op as u8)?;
        self.stats.bytes_up += w_batch(&mut remote.wr, &batch)?;
        remote.wr.flush()?;
        let secs = f64::from_bits(r_u64(&mut remote.rd)?);
        self.stats.server_compute_s += secs;
        let outs = r_batch(&mut remote.rd, &self.client.module)?;
        self.stats.bytes_down += outs.iter().flatten().map(|c| ct_to_bytes(c).map(|b| b.len() as u64).unwrap_or(0)).sum::<u64>();
        self.stats.round_trips += 1;
        let t = Instant::now();
        let ys = outs.iter().map(|cts| self.client.decrypt(cts, rows)).collect::<Result<_>>();
        self.stats.client_crypto_s += t.elapsed().as_secs_f64();
        ys
    }

    fn rope(&self, x: &mut [f64], pos: usize) {
        let hd = self.public.transformer.cfg.head_dim();
        // partial RoPE (GLM): only the first rotary_dim dims of each head rotate
        let half = self.rope_inv.len();
        for head in x.chunks_mut(hd) {
            for i in 0..half {
                let (s, c) = (pos as f64 * self.rope_inv[i]).sin_cos();
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * c - b * s;
                head[i + half] = b * c + a * s;
            }
        }
    }

    /// Run positions `start..start+xs.len()` (embeddings `xs`) through all layers.
    /// Returns the final residual stream for those positions.
    /// Client-side attention for one layer: RoPE, KV cache append, causal softmax(QKᵀ)V.
    fn attend(&mut self, layer: usize, qkv: &[Vec<f64>], start: usize) -> Vec<Vec<f64>> {
        if self.public.transformer.cfg.mla.is_some() {
            return self.attend_mla(layer, qkv, start).expect("MLA expansion (public weights)");
        }
        let cfg = self.public.transformer.cfg.clone();
        let (d, hd, nh) = (cfg.q_dim(), cfg.head_dim(), cfg.num_attention_heads);
        let kvd = cfg.num_key_value_heads * hd;
        // Qwen3: per-head RMSNorm of q and k before RoPE (pre-cached public gains, zero Tensor alloc)
        let qn = self.layer_norms[layer].q_norm.as_deref();
        let kn = self.layer_norms[layer].k_norm.as_deref();
        let head_norm = |x: &mut [f64], g: Option<&[f64]>| {
            if let Some(g) = g {
                for h in x.chunks_mut(hd) {
                    let r = (h.iter().map(|v| v * v).sum::<f64>() / hd as f64 + cfg.rms_norm_eps).sqrt();
                    for (v, w) in h.iter_mut().zip(g) {
                        *v = *v / r * w;
                    }
                }
            }
        };
        let mut attn_out = Vec::with_capacity(qkv.len());
        let bias = self.qkv_bias.get(layer).cloned().flatten();
        // tree speculation: depth and ancestor set per row (rows are appended to the KV cache at
        // start + i; row i attends to the committed prefix and to its ancestors, at RoPE position
        // start + depth(i))
        let tree: Option<Vec<(usize, Vec<usize>)>> = self.tree_parents.as_ref().map(|parents| {
            (0..qkv.len())
                .map(|i| {
                    let mut anc = vec![i];
                    let mut cur = parents.get(i).copied().flatten();
                    while let Some(p) = cur {
                        anc.push(p);
                        cur = parents.get(p).copied().flatten();
                    }
                    anc.reverse();
                    (anc.len() - 1, anc)
                })
                .collect()
        });
        for (i, y) in qkv.iter().enumerate() {
            let pos = match &tree {
                Some(t) => start + t[i].0,
                None => start + i,
            };
            let visible: Vec<usize> = match &tree {
                Some(t) => (0..start).chain(t[i].1.iter().map(|r| start + r)).collect(),
                None => (0..=start + i).collect(),
            };
            let biased;
            let y = match &bias {
                Some(b) => {
                    biased = y.iter().zip(b).map(|(a, c)| a + c).collect::<Vec<f64>>();
                    &biased
                }
                None => y,
            };
            let mut q = y[..d].to_vec();
            let mut k = y[d..d + kvd].to_vec();
            let v = y[d + kvd..].to_vec();
            head_norm(&mut q, qn);
            head_norm(&mut k, kn);
            self.rope(&mut q, pos);
            self.rope(&mut k, pos);
            self.kv[layer].push((k, v));
            let mut o = vec![0.0f64; d];
            for head in 0..nh {
                let g = head / cfg.n_rep();
                let qh = &q[head * hd..(head + 1) * hd];
                let scores: Vec<f64> = visible
                    .iter()
                    .map(|&j| &self.kv[layer][j].0)
                    .map(|kk| qh.iter().zip(&kk[g * hd..(g + 1) * hd]).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt())
                    .collect();
                let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for (j, vv) in visible.iter().map(|&j| &self.kv[layer][j].1).enumerate() {
                    let p = e[j] / z;
                    for t in 0..hd {
                        o[head * hd + t] += p * vv[g * hd + t];
                    }
                }
            }
            attn_out.push(o);
        }
        attn_out
    }

    /// Multi-head latent attention on the client. The workers computed stage 1 on shares,
    /// `[q_a (or q) | kv_a | k_rope]`; the client (which sees these plaintext activations anyway)
    /// applies the latent RMSNorms, the public expansions q_b / kv_b, interleaved RoPE and
    /// attention with qk width nope+rope and v width v. Output: heads × v (the o_proj input).
    fn attend_mla(&mut self, layer: usize, qkv: &[Vec<f64>], start: usize) -> Result<Vec<Vec<f64>>> {
        let cfg = self.public.transformer.cfg.clone();
        let m = cfg.mla.context("not MLA")?;
        let w = self.public.transformer.layers[layer].mla.as_ref().context("MLA weights missing")?;
        let (nh, eps) = (cfg.num_attention_heads, cfg.rms_norm_eps);
        let (qk, half) = (m.nope + m.rope, m.rope / 2);
        let qa_w = m.q_lora.unwrap_or(nh * qk);
        let vecf = |t: &candle_core::Tensor| -> Result<Vec<f64>> { Ok(t.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?.into_iter().map(f64::from).collect()) };
        let normed = |x: &[f64], g: &[f64]| -> Vec<f64> { let r = rms(x, eps); x.iter().zip(g).map(|(a, b)| a / r * b).collect() };
        let matvec = |wt: &candle_core::Tensor, x: &[f64]| -> Result<Vec<f64>> {
            let xt = candle_core::Tensor::from_vec(x.iter().map(|v| *v as f32).collect::<Vec<f32>>(), (1, x.len()), &candle_core::Device::Cpu)?;
            Ok(xt.matmul(&wt.to_dtype(candle_core::DType::F32)?.t()?)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f64::from).collect())
        };
        let qa_g = match &w.q_a_norm { Some(g) => Some(vecf(g)?), None => None };
        let kv_g = vecf(&w.kv_a_norm)?;
        // interleaved RoPE in HF's output layout: [even·c − odd·s | odd·c + even·s] (× the YaRN factor)
        let cf = cfg.rope_cos_factor();
        let rope = |x: &mut [f64], pos: usize, inv: &[f64]| {
            let src = x.to_vec();
            for i in 0..half {
                let (s, c) = (pos as f64 * inv[i]).sin_cos();
                let (s, c) = (s * cf, c * cf);
                let (a, b) = (src[2 * i], src[2 * i + 1]);
                x[i] = a * c - b * s;
                x[half + i] = b * c + a * s;
            }
        };
        let inv = self.rope_inv.clone();
        let mut out = Vec::with_capacity(qkv.len());
        for (i, y) in qkv.iter().enumerate() {
            let pos = start + i;
            ensure!(y.len() == qa_w + m.kv_lora + m.rope, "MLA stage-1 width {} != {}", y.len(), qa_w + m.kv_lora + m.rope);
            let qr = match &qa_g { Some(g) => normed(&y[..qa_w], g), None => y[..qa_w].to_vec() };
            // without a q low rank (DeepSeek-V2-Lite) stage 1 is q_proj itself: q is already complete
            let mut q = if m.q_lora.is_some() { matvec(&w.q_b_f32()?, &qr)? } else { qr };
            let c = normed(&y[qa_w..qa_w + m.kv_lora], &kv_g);
            let kvx = matvec(&w.kv_b_f32()?, &c)?;
            let mut krot = y[qa_w + m.kv_lora..].to_vec();
            rope(&mut krot, pos, &inv);
            let mut k = Vec::with_capacity(nh * qk);
            let mut v = Vec::with_capacity(nh * m.v);
            for h in 0..nh {
                rope(&mut q[h * qk + m.nope..(h + 1) * qk], pos, &inv);
                let kvh = &kvx[h * (m.nope + m.v)..(h + 1) * (m.nope + m.v)];
                k.extend_from_slice(&kvh[..m.nope]);
                k.extend_from_slice(&krot);
                v.extend_from_slice(&kvh[m.nope..]);
            }
            self.kv[layer].push((k, v));
            let mut o = vec![0.0f64; nh * m.v];
            let scale = 1.0 / cfg.mla_scale();
            for h in 0..nh {
                let qh = &q[h * qk..(h + 1) * qk];
                let scores: Vec<f64> = self.kv[layer][..=pos]
                    .iter()
                    .map(|(kk, _)| qh.iter().zip(&kk[h * qk..(h + 1) * qk]).map(|(a, b)| a * b).sum::<f64>() / scale)
                    .collect();
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for (j, (_, vv)) in self.kv[layer][..=pos].iter().enumerate() {
                    let p = e[j] / z;
                    for t in 0..m.v {
                        o[h * m.v + t] += p * vv[h * m.v + t];
                    }
                }
            }
            out.push(o);
        }
        Ok(out)
    }

    /// Fused protocol (secret-sharing transport): 2 rounds per layer instead of 4.
    /// RMSNorm is a per-vector scalar 1/r, so the next projection of a normalised
    /// residual is linear in its parts and the client applies 1/r after reconstruction:
    ///   round A: [a | h]  -> [W_o a | W_gu' h + (W_gu' W_o) a],   GU = (..)/rms(h + W_o a)
    ///   round B: [m | h'] -> [W_d m | W_qkv' h' + (W_qkv' W_d) m], QKV_{l+1} = (..)/rms(h' + W_d m)
    pub fn forward_fused(&mut self, h: Vec<Vec<f64>>, start: usize) -> Result<Vec<Vec<f64>>> {
        self.forward_fused_with_progress(h, start, |_, _| {})
    }

    /// Execute layers `[start_layer..num_layers)` via secret-sharing (Shamir or Ring32) starting
    /// from a hidden state `h` produced by an upstream shard (e.g. an attested TEE shard
    /// `[0..start_layer)` under `privacy_policy=any_approved`).
    pub fn forward_fused_from_layer(
        &mut self,
        h: Vec<Vec<f64>>,
        start_layer: usize,
        start: usize,
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_fused_inner(h, Some(start_layer), start, |_, _| {})
    }

    /// Like [`Self::forward_fused`], invoking `on_layer(layers_done, total_layers)` after each
    /// completed transformer layer so callers can stream real progress and feed watchdog timers.
    pub fn forward_fused_with_progress(
        &mut self,
        h: Vec<Vec<f64>>,
        start: usize,
        on_layer: impl FnMut(usize, usize),
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_fused_inner(h, None, start, on_layer)
    }

    fn forward_fused_inner(
        &mut self,
        mut h: Vec<Vec<f64>>,
        forced_start_layer: Option<usize>,
        start: usize,
        mut on_layer: impl FnMut(usize, usize),
    ) -> Result<Vec<Vec<f64>>> {
        // local attention: the plain path is already 2 rounds per layer (GU, down)
        if forced_start_layer.is_none()
            && (!matches!(self.remote, Transport::Shares(_)) || self.local_attn.is_some())
        {
            return self.forward_with_progress(h, start, on_layer);
        }
        let cfg = self.public.transformer.cfg.clone();
        cfg.check_context(start + h.len())?;
        let (d, nl, inter, eps) = (cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size, cfg.rms_norm_eps);
        let (qkv_rows, _) = Op::Qkv.shape(&cfg);
        let norm = |v: &Vec<f64>| -> Vec<f64> { let r = rms(v, eps); v.iter().map(|x| x / r).collect() };
        let cat = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> { a.iter().zip(b).map(|(x, y)| x.iter().chain(y).cloned().collect()).collect() };
        let call = |s: &mut Self, layer: usize, op: usize, rows: usize, xs: &[Vec<f64>], split: usize| -> Result<Vec<Vec<f64>>> {
            let Transport::Shares(ss) = &mut s.remote else { unreachable!() };
            let t = Instant::now();
            let r = ss.apply_split(layer, op, rows, xs, split);
            let dt = t.elapsed().as_secs_f64();
            s.stats.server_compute_s += dt;
            s.stats.round_trips += 1;
            if r.is_ok() {
                cost_update(&s.public.model_id, cost_bucket(xs.len()), Some(dt), None);
            }
            r
        };
        let k = if let Some(sl) = forced_start_layer {
            ensure!(sl <= nl, "start_layer {sl} exceeds num_layers {nl}");
            sl
        } else {
            // the first `k` layers on this trusted client when that is cheaper than their rounds
            let k = self.choose_local_k(h.len(), 2.0);
            for layer in 0..k {
                self.local_layer(layer, &mut h, start)?;
                on_layer(layer + 1, nl);
            }
            self.stats.local_layers = k;
            if k > 0 {
                self.stats.local_layer_passes += 1;
            }
            k
        };
        if k == nl {
            return Ok(h);
        }
        let xs: Vec<Vec<f64>> = h.iter().map(norm).collect();
        let mut qkv = call(self, k, 0, qkv_rows, &xs, qkv_rows)?;
        for layer in k..nl {
            let tp = Instant::now();
            let a = self.attend(layer, &qkv, start);
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            let y = call(self, layer, 4, d + 2 * inter, &cat(&a, &h), d)?;
            let tp = Instant::now();
            let mut m = Vec::with_capacity(h.len());
            for (hv, yv) in h.iter_mut().zip(&y) {
                for (x, o) in hv.iter_mut().zip(&yv[..d]) {
                    *x += o;
                }
                let r = rms(hv, eps);
                let gu = &yv[d..];
                let mut mv: Vec<f64> = (0..inter).map(|j| { let g = gu[j] / r; g / (1.0 + (-g).exp()) * (gu[inter + j] / r) }).collect();
                let xn: Vec<f64> = hv.iter().map(|x| x / r).collect();
                moe_gate_acts(self.public, layer, &xn, &mut mv)?;
                m.push(mv);
            }
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            if layer + 1 < nl {
                let y = call(self, layer, 5, d + qkv_rows, &cat(&m, &h), d)?;
                let tp = Instant::now();
                qkv = Vec::with_capacity(h.len());
                for (hv, yv) in h.iter_mut().zip(&y) {
                    for (x, o) in hv.iter_mut().zip(&yv[..d]) {
                        *x += o;
                    }
                    let r = rms(hv, eps);
                    qkv.push(yv[d..].iter().map(|v| v / r).collect());
                }
                self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            } else {
                let y = call(self, layer, 3, d, &m, d)?;
                for (hv, yv) in h.iter_mut().zip(&y) {
                    for (x, o) in hv.iter_mut().zip(yv) {
                        *x += o;
                    }
                }
            }
            on_layer(layer + 1, nl);
        }
        Ok(h)
    }

    /// Run QKV and O projections on this trusted client from now on (see [`LocalAttention`]).
    pub fn set_local_attention(&mut self, la: std::sync::Arc<LocalAttention>) -> Result<()> {
        ensure!(la.model_id == self.public.model_id, "local attention for {} on a {} session", la.model_id, self.public.model_id);
        self.local_attn = Some(la);
        Ok(())
    }

    pub fn local_attention(&self) -> bool {
        self.local_attn.is_some()
    }

    /// Hold whole layers on this trusted client (see [`LocalLayers`]); how many run locally is
    /// decided per pass from measured costs.
    pub fn set_local_layers(&mut self, ll: std::sync::Arc<LocalLayers>) -> Result<()> {
        ensure!(ll.model_id == self.public.model_id, "local layers for {} on a {} session", ll.model_id, self.public.model_id);
        self.local_layers = Some(ll);
        Ok(())
    }

    /// Local layers for a pass of `n` tokens with `rounds_per_layer` rounds per outsourced layer:
    /// all held layers when a local layer costs less than its rounds, none otherwise (20%
    /// hysteresis around the current choice). Unmeasured remote rounds: stay remote so they
    /// get measured. `LATENT0_LOCAL_LAYERS=N` fixes the count (0 = off).
    fn choose_local_k(&mut self, n: usize, rounds_per_layer: f64) -> usize {
        let Some(ll) = &self.local_layers else { return 0 };
        let nl = self.public.transformer.cfg.num_hidden_layers;
        if let Some(fixed) = std::env::var("LATENT0_LOCAL_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.local_k = fixed.min(ll.k).min(nl);
            return self.local_k;
        }
        let bucket = cost_bucket(n);
        if let Some(k) = self.local_k_session[bucket] {
            self.local_k = k;
            return k;
        }
        let (round_s, layer_s) = cost_get(&self.public.model_id, bucket);
        let k = if round_s <= 0.0 {
            0
        } else if layer_s <= 0.0 {
            ll.k // remote measured, local not yet: try local once (it is measured as it runs)
        } else {
            let ratio = layer_s / (rounds_per_layer * round_s);
            let local_now = self.local_k > 0;
            if (local_now && ratio < 1.2) || (!local_now && ratio < 0.8) { ll.k } else { 0 }
        };
        self.local_k = k.min(nl);
        // fixed for this session once both costs were measured (until then the choice is the
        // measuring default and may change once, from remote to the measured best)
        if round_s > 0.0 && layer_s > 0.0 {
            self.local_k_session[bucket] = Some(self.local_k);
        }
        self.local_k
    }

    /// One whole layer on this trusted client.
    fn local_layer(&mut self, layer: usize, h: &mut [Vec<f64>], start: usize) -> Result<()> {
        let ll = self.local_layers.clone().context("no local layers")?;
        let cfg = self.public.transformer.cfg.clone();
        let (eps, inter) = (cfg.rms_norm_eps, cfg.intermediate_size);
        let t = Instant::now();
        let norm = |v: &Vec<f64>| -> Vec<f64> { let r = rms(v, eps); v.iter().map(|x| x / r).collect() };
        let xn: Vec<Vec<f64>> = h.iter().map(norm).collect();
        let qkv = LocalAttention::apply(&ll.stage1_t[layer], &xn)?;
        let a = self.attend(layer, &qkv, start);
        let o = LocalAttention::apply(&ll.o_t[layer], &a)?;
        for (hv, ov) in h.iter_mut().zip(&o) {
            for (x, y) in hv.iter_mut().zip(ov) {
                *x += y;
            }
        }
        let xn: Vec<Vec<f64>> = h.iter().map(norm).collect();
        let gu = LocalAttention::apply(&ll.gu_t[layer], &xn)?;
        let m: Vec<Vec<f64>> = gu.iter().map(|y| (0..inter).map(|j| { let g = y[j]; g / (1.0 + (-g).exp()) * y[inter + j] }).collect()).collect();
        let dn = LocalAttention::apply(&ll.down_t[layer], &m)?;
        for (hv, dv) in h.iter_mut().zip(&dn) {
            for (x, y) in hv.iter_mut().zip(dv) {
                *x += y;
            }
        }
        let dt = t.elapsed().as_secs_f64();
        self.stats.client_plain_s += dt;
        cost_update(&self.public.model_id, cost_bucket(h.len()), None, Some(dt));
        Ok(())
    }

    /// Whether RMSNorm gains are folded into the server's quantized matrices (`true` for legacy
    /// i16/i32, `false` for `q4_g32` where the client multiplies by the public norm gains).
    pub fn norms_folded(&self) -> bool {
        match &self.remote {
            Transport::Shares(ss) => ss.norms_folded(),
            _ => true,
        }
    }

    pub fn forward(&mut self, h: Vec<Vec<f64>>, start: usize) -> Result<Vec<Vec<f64>>> {
        self.forward_with_progress(h, start, |_, _| {})
    }

    /// Like [`Self::forward`], invoking `on_layer(layers_done, total_layers)` after each layer.
    pub fn forward_with_progress(
        &mut self,
        mut h: Vec<Vec<f64>>,
        start: usize,
        mut on_layer: impl FnMut(usize, usize),
    ) -> Result<Vec<Vec<f64>>> {
        let progress = std::io::IsTerminal::is_terminal(&std::io::stderr());
        let cfg = self.public.transformer.cfg.clone();
        cfg.check_context(start + h.len())?;
        let eps = cfg.rms_norm_eps;
        let norms_folded = self.norms_folded();
        // Dynamic 2-hop chained Ring64 path for unfused dense models (`Qwen2.5-7B/14B/32B/72B`):
        // executes `O -> Gu` and `Down -> Qkv_{l+1}` in 2 RTTs/layer instead of 4 (-50% WAN RTTs!)
        // with zero extra weight RAM, zero product matrices, and dual F_{2^61-1} Freivalds checks.
        let use_ring64_chain = norms_folded
            && self.local_attn.is_none()
            && cfg.moe.is_none()
            && matches!(&self.remote, Transport::Shares(ss) if ss.can_chain_ring64_structural(0, 1, 0, 2));
        if use_ring64_chain {
            let nl = cfg.num_hidden_layers;
            let (d, inter) = (cfg.hidden_size, cfg.intermediate_size);
            let (qkv_rows, _) = Op::Qkv.shape(&cfg);
            let k = self.choose_local_k(h.len(), 2.0);
            for layer in 0..k {
                self.local_layer(layer, &mut h, start)?;
                on_layer(layer + 1, nl);
            }
            self.stats.local_layers = k;
            if k > 0 {
                self.stats.local_layer_passes += 1;
            }
            if k == nl {
                return Ok(h);
            }
            let norm = |v: &Vec<f64>| -> Vec<f64> {
                let r = rms(v, eps);
                v.iter().map(|x| x / r).collect()
            };
            let xs0: Vec<Vec<f64>> = h.iter().map(norm).collect();
            let mut qkv = self.remote(k, Op::Qkv, &xs0)?;
            for layer in k..nl {
                let tp = Instant::now();
                let attn_out = self.attend(layer, &qkv, start);
                self.stats.client_plain_s += tp.elapsed().as_secs_f64();

                // Hop A: `O -> Gu` in ONE RTT (fallback to separate O + Gu if any layer skips chain).
                let chain_a = {
                    let Transport::Shares(ss) = &mut self.remote else { unreachable!() };
                    let t = Instant::now();
                    let r = ss.apply_chain_ring64(layer, 1, layer, 2, d, 2 * inter, &attn_out, &h)?;
                    if r.is_some() {
                        self.stats.server_compute_s += t.elapsed().as_secs_f64();
                        self.stats.round_trips += 1;
                    }
                    r
                };
                let m = if let Some((o, gu_unnorm)) = chain_a {
                    let tp = Instant::now();
                    let mut m_vec = Vec::with_capacity(h.len());
                    for ((hv, ov), guv) in h.iter_mut().zip(&o).zip(&gu_unnorm) {
                        for (x, &oi) in hv.iter_mut().zip(ov) {
                            *x += oi;
                        }
                        let r = rms(hv, eps);
                        let mv: Vec<f64> = (0..inter)
                            .map(|j| {
                                let g = guv[j] / r;
                                (g / (1.0 + (-g).exp())) * (guv[inter + j] / r)
                            })
                            .collect();
                        m_vec.push(mv);
                    }
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    m_vec
                } else {
                    let o = self.remote(layer, Op::O, &attn_out)?;
                    let tp = Instant::now();
                    for (hv, ov) in h.iter_mut().zip(&o) {
                        for (a, b) in hv.iter_mut().zip(ov) {
                            *a += b;
                        }
                    }
                    let xs_gu: Vec<Vec<f64>> = h.iter().map(norm).collect();
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    let gu = self.remote(layer, Op::Gu, &xs_gu)?;
                    let tp = Instant::now();
                    let m_vec: Vec<Vec<f64>> = gu
                        .iter()
                        .map(|v| {
                            (0..inter)
                                .map(|j| {
                                    let g = v[j];
                                    (g / (1.0 + (-g).exp())) * v[inter + j]
                                })
                                .collect()
                        })
                        .collect();
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    m_vec
                };

                // Hop B: `Down -> Qkv_{l+1}` in ONE RTT (or plain `Down` on final layer).
                if layer + 1 < nl {
                    let chain_b = {
                        let Transport::Shares(ss) = &mut self.remote else { unreachable!() };
                        let t = Instant::now();
                        let r = ss.apply_chain_ring64(layer, 3, layer + 1, 0, d, qkv_rows, &m, &h)?;
                        if r.is_some() {
                            self.stats.server_compute_s += t.elapsed().as_secs_f64();
                            self.stats.round_trips += 1;
                        }
                        r
                    };
                    if let Some((dn, qkv_unnorm)) = chain_b {
                        let tp = Instant::now();
                        qkv = Vec::with_capacity(h.len());
                        for ((hv, dnv), qv) in h.iter_mut().zip(&dn).zip(&qkv_unnorm) {
                            for (x, &di) in hv.iter_mut().zip(dnv) {
                                *x += di;
                            }
                            let r = rms(hv, eps);
                            qkv.push(qv.iter().map(|&v| v / r).collect());
                        }
                        self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    } else {
                        let dn = self.remote(layer, Op::Down, &m)?;
                        let tp = Instant::now();
                        for (hv, dnv) in h.iter_mut().zip(&dn) {
                            for (a, b) in hv.iter_mut().zip(dnv) {
                                *a += b;
                            }
                        }
                        let xs_next: Vec<Vec<f64>> = h.iter().map(norm).collect();
                        self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                        qkv = self.remote(layer + 1, Op::Qkv, &xs_next)?;
                    }
                } else {
                    let dn = self.remote(layer, Op::Down, &m)?;
                    let tp = Instant::now();
                    for (hv, dnv) in h.iter_mut().zip(&dn) {
                        for (a, b) in hv.iter_mut().zip(dnv) {
                            *a += b;
                        }
                    }
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                }
                on_layer(layer + 1, nl);
            }
            return Ok(h);
        }
        // plain path: 2 rounds per outsourced layer with local attention, else 4
        let rpl = if self.local_attn.is_some() { 2.0 } else { 4.0 };
        let k = self.choose_local_k(h.len(), rpl);
        self.stats.local_layers = k;
        if k > 0 {
            self.stats.local_layer_passes += 1;
        }
        for layer in 0..cfg.num_hidden_layers {
            if layer < k {
                self.local_layer(layer, &mut h, start)?;
                on_layer(layer + 1, cfg.num_hidden_layers);
                continue;
            }
            let tp = Instant::now();
            let xs: Vec<Vec<f64>> = if norms_folded {
                h.iter().map(|v| { let r = rms(v, eps); v.iter().map(|x| x / r).collect() }).collect()
            } else {
                let g1 = &self.layer_norms[layer].attn_norm;
                h.iter().map(|v| {
                    let r = rms(v, eps);
                    v.iter().zip(g1).map(|(x, &g)| (x / r) * g).collect()
                }).collect()
            };
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            let qkv = match self.local_attn.clone() {
                Some(la) => {
                    // plaintext on this trusted client: input RMSNorm gain folded into stage 1
                    let tp = Instant::now();
                    let xn: Vec<Vec<f64>> = h.iter().map(|v| { let r = rms(v, eps); v.iter().map(|x| x / r).collect() }).collect();
                    let y = LocalAttention::apply(&la.stage1_t[layer], &xn)?;
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    y
                }
                None => self.remote(layer, Op::Qkv, &xs)?,
            };
            let tp = Instant::now();
            let attn_out = self.attend(layer, &qkv, start);
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            let o = match self.local_attn.clone() {
                Some(la) => {
                    let tp = Instant::now();
                    let y = LocalAttention::apply(&la.o_t[layer], &attn_out)?;
                    self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                    y
                }
                None => self.remote(layer, Op::O, &attn_out)?,
            };
            let tp = Instant::now();
            for (hv, ov) in h.iter_mut().zip(&o) {
                for (a, b) in hv.iter_mut().zip(ov) {
                    *a += b;
                }
            }
            let xs_raw: Vec<Vec<f64>> = h.iter().map(|v| { let r = rms(v, eps); v.iter().map(|x| x / r).collect() }).collect();
            let xs_gu: Vec<Vec<f64>> = if norms_folded {
                xs_raw.clone()
            } else {
                let g2 = &self.layer_norms[layer].mlp_norm_f64;
                xs_raw.iter().map(|v| v.iter().zip(g2).map(|(x, &g)| x * g).collect()).collect()
            };
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            let dn = if self.sparse_moe_layer(layer) {
                let moe = cfg.moe.unwrap();
                let inter = cfg.intermediate_size;
                let ei = moe.expert_inter;
                let routed_end = moe.experts * ei;
                let has_shared = moe.shared > 0 && routed_end < inter;
                let shared_end = if has_shared { (routed_end + moe.shared * ei).min(inter) } else { routed_end };
                let shared_w = shared_end - routed_end;

                // 1. Evaluate client-side router on all tokens in the batch independently.
                let tp = Instant::now();
                let gates = moe_route_batch(self.public, layer, &self.layer_norms[layer], &xs_raw)?;
                let n_tok = h.len();
                let (gu_sparse, down_sparse, tok_experts_opt, active_experts, routed_w, active_w, total_act_slots) =
                    if n_tok == 1 {
                        let mut active_experts: Vec<usize> = (0..moe.experts)
                            .filter(|&e| gates[0][e] != 0.0)
                            .collect();
                        if active_experts.is_empty() {
                            active_experts.push(0);
                        }
                        let routed_w = active_experts.len() * ei;
                        let active_w = routed_w + shared_w;
                        let mut gu_row_ranges = Vec::with_capacity(2 * (active_experts.len() + usize::from(has_shared)));
                        for &e in &active_experts {
                            gu_row_ranges.push([e * ei, (e + 1) * ei]);
                        }
                        if has_shared {
                            gu_row_ranges.push([routed_end, shared_end]);
                        }
                        for &e in &active_experts {
                            gu_row_ranges.push([inter + e * ei, inter + (e + 1) * ei]);
                        }
                        if has_shared {
                            gu_row_ranges.push([inter + routed_end, inter + shared_end]);
                        }
                        let mut down_col_ranges = Vec::with_capacity(active_experts.len() + usize::from(has_shared));
                        for &e in &active_experts {
                            down_col_ranges.push([e * ei, (e + 1) * ei]);
                        }
                        if has_shared {
                            down_col_ranges.push([routed_end, shared_end]);
                        }
                        let gu_sparse = crate::ss::SparseRound {
                            selection: crate::worker::SparseSelection::Rows(gu_row_ranges),
                            active_experts: active_experts.clone(),
                            per_token_experts: Vec::new(),
                            has_shared,
                        };
                        let down_sparse = crate::ss::SparseRound {
                            selection: crate::worker::SparseSelection::Cols(down_col_ranges),
                            active_experts: active_experts.clone(),
                            per_token_experts: Vec::new(),
                            has_shared,
                        };
                        let total_act_slots = active_experts.len();
                        (gu_sparse, down_sparse, None, active_experts, routed_w, active_w, total_act_slots)
                    } else {
                        // Per-token sparse MoE batch execution: each token ONLY computes/transmits
                        // its own `top_k` experts (eliminating the batch-union explosion in both
                        // speculative verification and prompt prefill!).
                        let mut per_tok: Vec<Vec<usize>> = gates
                            .iter()
                            .map(|row| (0..moe.experts).filter(|&e| row[e] != 0.0).collect())
                            .collect();
                        let target_k = per_tok.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
                        for v in &mut per_tok {
                            if v.len() < target_k {
                                for e in 0..moe.experts {
                                    if !v.contains(&e) {
                                        v.push(e);
                                        if v.len() == target_k {
                                            break;
                                        }
                                    }
                                }
                                v.sort_unstable();
                            }
                        }
                        let mut union_experts: Vec<usize> = (0..moe.experts)
                            .filter(|&e| per_tok.iter().any(|v| v.contains(&e)))
                            .collect();
                        if union_experts.is_empty() {
                            union_experts.push(0);
                        }
                        let routed_w = target_k * ei;
                        let active_w = routed_w + shared_w;
                        let mut gu_tok_ranges = Vec::with_capacity(n_tok);
                        let mut down_tok_ranges = Vec::with_capacity(n_tok);
                        for exps in &per_tok {
                            let mut gr = Vec::with_capacity(2 * (exps.len() + usize::from(has_shared)));
                            for &e in exps {
                                gr.push([e * ei, (e + 1) * ei]);
                            }
                            if has_shared {
                                gr.push([routed_end, shared_end]);
                            }
                            for &e in exps {
                                gr.push([inter + e * ei, inter + (e + 1) * ei]);
                            }
                            if has_shared {
                                gr.push([inter + routed_end, inter + shared_end]);
                            }
                            let mut dr = Vec::with_capacity(exps.len() + usize::from(has_shared));
                            for &e in exps {
                                dr.push([e * ei, (e + 1) * ei]);
                            }
                            if has_shared {
                                dr.push([routed_end, shared_end]);
                            }
                            gu_tok_ranges.push(gr);
                            down_tok_ranges.push(dr);
                        }
                        let total_act_slots: usize = per_tok.iter().map(|v| v.len()).sum();
                        let gu_sparse = crate::ss::SparseRound {
                            selection: crate::worker::SparseSelection::TokenRows(gu_tok_ranges),
                            active_experts: union_experts.clone(),
                            per_token_experts: per_tok.clone(),
                            has_shared,
                        };
                        let down_sparse = crate::ss::SparseRound {
                            selection: crate::worker::SparseSelection::TokenCols(down_tok_ranges),
                            active_experts: union_experts.clone(),
                            per_token_experts: per_tok.clone(),
                            has_shared,
                        };
                        (gu_sparse, down_sparse, Some(per_tok), union_experts, routed_w, active_w, total_act_slots)
                    };
                self.stats.client_plain_s += tp.elapsed().as_secs_f64();

                // 2. Dispatch ONLY each token's selected experts' `gate_proj` + `up_proj` rows.
                let gu_act = self.remote_sparse(layer, Op::Gu, &xs_gu, &gu_sparse)?;

                // 3. Apply SiLU(gate) * up * per-token routing weight ONLY on active experts.
                let tp = Instant::now();
                let mut m_act: Vec<Vec<f64>> = Vec::with_capacity(h.len());
                for (t_idx, y) in gu_act.iter().enumerate() {
                    let mut mv = vec![0.0f64; active_w];
                    let exps: &[usize] = match &tok_experts_opt {
                        Some(pt) => pt[t_idx].as_slice(),
                        None => active_experts.as_slice(),
                    };
                    for (slot, &e) in exps.iter().enumerate() {
                        let gw = gates[t_idx][e] as f64;
                        if gw == 0.0 {
                            continue;
                        }
                        let off = slot * ei;
                        for j in 0..ei {
                            let g = y[off + j];
                            mv[off + j] = (g / (1.0 + (-g).exp())) * y[active_w + off + j] * gw;
                        }
                    }
                    if has_shared {
                        for j in 0..shared_w {
                            let g = y[routed_w + j];
                            mv[routed_w + j] = (g / (1.0 + (-g).exp())) * y[active_w + routed_w + j];
                        }
                    }
                    m_act.push(mv);
                }
                self.stats.client_plain_s += tp.elapsed().as_secs_f64();

                // 4. Dispatch ONLY each token's selected experts' `down_proj` columns with compact active shares.
                let dn = self.remote_sparse(layer, Op::Down, &m_act, &down_sparse)?;
                if let Transport::Shares(ss) = &mut self.remote {
                    ss.record_moe_eval_exact(moe.experts, total_act_slots, h.len(), has_shared);
                }
                dn
            } else {
                let gu = self.remote(layer, Op::Gu, &xs_gu)?;
                let tp = Instant::now();
                let inter = cfg.intermediate_size;
                let mut m: Vec<Vec<f64>> = gu
                    .iter()
                    .map(|y| (0..inter).map(|j| { let g = y[j]; g / (1.0 + (-g).exp()) * y[inter + j] }).collect())
                    .collect();
                for (mv, xn) in m.iter_mut().zip(&xs_raw) {
                    moe_gate_acts(self.public, layer, xn, mv)?;
                }
                self.stats.client_plain_s += tp.elapsed().as_secs_f64();
                let dn = self.remote(layer, Op::Down, &m)?;
                if let (Some(moe), true) = (cfg.moe, self.public.transformer.layers[layer].router.is_some()) {
                    if let Transport::Shares(ss) = &mut self.remote {
                        let has_shared = moe.experts * moe.expert_inter < cfg.intermediate_size;
                        ss.record_moe_eval(moe.experts, moe.experts, h.len(), has_shared);
                    }
                }
                dn
            };
            let tp = Instant::now();
            for (hv, dv) in h.iter_mut().zip(&dn) {
                for (a, b) in hv.iter_mut().zip(dv) {
                    *a += b;
                }
            }
            self.stats.client_plain_s += tp.elapsed().as_secs_f64();
            if progress {
                eprint!("\r[client] layer {:>2}/{} done", layer + 1, cfg.num_hidden_layers);
            }
            on_layer(layer + 1, cfg.num_hidden_layers);
        }
        if progress {
            eprintln!();
        }
        Ok(h)
    }

    /// LM head for several positions in one round.
    pub fn lm_head_many(&mut self, hs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if self.local_lm_head {
            return local_logits(self.public, hs);
        }
        let eps = self.public.transformer.cfg.rms_norm_eps;
        let xs: Vec<Vec<f64>> = if self.norms_folded() {
            hs.iter().map(|h| { let r = rms(h, eps); h.iter().map(|v| v / r).collect() }).collect()
        } else {
            let gn = self.public.final_norm.to_vec1::<f32>()?;
            hs.iter().map(|h| {
                let r = rms(h, eps);
                h.iter().zip(&gn).map(|(v, &g)| (v / r) * (g as f64)).collect()
            }).collect()
        };
        self.remote(0, Op::LmHead, &xs)
    }

    /// Plain 4-round forward pass is allowed by the session's signed plan.
    pub fn plain_ops_available(&self) -> bool {
        match &self.remote {
            Transport::Shares(ss) => ss.plain_ops_available(),
            _ => true,
        }
    }

    /// (job id, model digest, plan digest) when this is a verified secret-sharing session.
    pub fn verified_identity(&self) -> Option<(String, String, String)> {
        match &self.remote {
            Transport::Shares(ss) => ss.verified_identity(),
            _ => None,
        }
    }

    /// Snapshot of verified worker readiness records after `load_pieces` completes.
    pub fn verified_ready_snapshot(&self) -> Option<serde_json::Value> {
        match &self.remote {
            Transport::Shares(ss) => ss.verified_ready_snapshot(),
            _ => None,
        }
    }

    /// Copy of the client-side KV cache for positions `0..len` (all layers).
    pub fn kv_prefix(&self, len: usize) -> Vec<Vec<(Vec<f64>, Vec<f64>)>> {
        self.kv.iter().map(|l| l[..len.min(l.len())].to_vec()).collect()
    }

    /// Positions currently in the KV cache.
    pub fn kv_len(&self) -> usize {
        self.kv.first().map_or(0, Vec::len)
    }

    /// Start from a cached KV prefix (the client's own earlier result for the same tokens).
    /// Attention is causal, so KV for positions `0..len` depends only on tokens `0..len`.
    pub fn restore_kv(&mut self, kv: &[Vec<(Vec<f64>, Vec<f64>)>], len: usize) -> Result<()> {
        anyhow::ensure!(self.kv_len() == 0, "restore_kv needs an empty session");
        anyhow::ensure!(kv.len() == self.kv.len(), "cached KV has the wrong layer count");
        for (dst, src) in self.kv.iter_mut().zip(kv) {
            anyhow::ensure!(src.len() >= len, "cached KV is shorter than the prefix");
            dst.extend_from_slice(&src[..len]);
        }
        Ok(())
    }

    /// Drop KV-cache entries beyond `len` positions (speculative decoding rollback).
    pub fn truncate_kv(&mut self, len: usize) {
        for l in self.kv.iter_mut() {
            l.truncate(len);
        }
    }

    /// After a tree pass: keep the committed prefix `..start` and the accepted rows `path` (in
    /// order; their RoPE positions are already `start + depth`), drop every other tree row.
    pub fn keep_tree_path(&mut self, start: usize, path: &[usize]) {
        for l in self.kv.iter_mut() {
            let kept: Vec<_> = path.iter().filter_map(|&r| l.get(start + r).cloned()).collect();
            l.truncate(start);
            l.extend(kept);
        }
    }

    /// Encrypted LM head for one position: returns logits.
    pub fn lm_head(&mut self, h: &[f64]) -> Result<Vec<f64>> {
        Ok(self.lm_head_many(&[h.to_vec()])?.remove(0))
    }

    pub fn embed(&mut self, ids: &[u32]) -> Result<Vec<Vec<f64>>> {
        let force_pir = matches!(
            std::env::var("LATENT0_EMBED_MODE").ok().as_deref(),
            Some("remote" | "remote-pir" | "pir" | "dpf-pir")
        );
        if force_pir || !self.public.has_local_embeddings() {
            match &mut self.remote {
                Transport::Shares(ss) => {
                    if force_pir || ss.can_run_verified_pir() {
                        return ss.embed_pir_batch(ids);
                    }
                    // Auto mode on a small quorum (n < t+2, e.g. 2- or 3-worker pool): cannot run
                    // verified DPF-PIR without lowering t, so load & cache the signed full client
                    // bundle locally once per model instead of re-reading/re-hashing every pass.
                    static FALLBACK_PUB: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<latent0::model::PublicModel>>>> = std::sync::OnceLock::new();
                    let cache = FALLBACK_PUB.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
                    let digest = ss
                        .vctx
                        .as_ref()
                        .map(|v| v.man.m.model_digest.clone())
                        .context("missing model digest for local embed fallback")?;
                    let cache_key = format!("{}|{digest}", self.public.model_id);
                    let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&cache_key).cloned();
                    let full_pub = match cached {
                        Some(p) => p,
                        None => {
                            let prev = std::env::var_os("LATENT0_EMBED_MODE");
                            unsafe { std::env::set_var("LATENT0_EMBED_MODE", "local") };
                            let loaded = (|| -> Result<latent0::model::PublicModel> {
                                let store = crate::registry::Store::open(crate::registry::default_dir())?;
                                crate::registry::load_or_fetch_client_model(&self.public.model_id, &store, &digest)
                            })();
                            match prev {
                                Some(v) => unsafe { std::env::set_var("LATENT0_EMBED_MODE", v) },
                                None => unsafe { std::env::remove_var("LATENT0_EMBED_MODE") },
                            }
                            let p = std::sync::Arc::new(loaded?);
                            cache.lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, p.clone());
                            p
                        }
                    };
                    ss.stats.embedding_mode = "local-fallback".into();
                    let e = full_pub.embed_ids(ids)?.to_vec2::<f32>()?;
                    return Ok(e.into_iter().map(|r| r.into_iter().map(|x| x as f64).collect()).collect());
                }
                #[cfg(feature = "ckks")]
                _ => anyhow::bail!("remote DPF-PIR embeddings require secret-sharing transport"),
            }
        }
        let e = self.public.embed_ids(ids)?.to_vec2::<f32>()?;
        Ok(e.into_iter().map(|r| r.into_iter().map(|x| x as f64).collect()).collect())
    }

    /// Mark the transition from prefill to autoregressive decode so critical-path profiling
    /// separates decode-only timings and prefill wire bytes from decode.
    pub fn mark_decode_start(&mut self) {
        self.stats.client_plain_decode_s = self.stats.client_plain_s;
        if let Transport::Shares(ss) = &mut self.remote {
            self.stats.prefill_wire_bytes_up = ss.stats.bytes_up;
            self.stats.prefill_wire_bytes_down = ss.stats.bytes_down;
            ss.mark_decode_start();
        }
    }

    pub fn finish(self) -> Result<RunStats> {
        let mut stats = self.stats;
        if stats.client_plain_decode_s > 0.0 || !stats.per_generated_token_wall_s.is_empty() {
            stats.client_plain_decode_s = (stats.client_plain_s - stats.client_plain_decode_s).max(0.0);
        }
        match self.remote {
#[cfg(feature = "ckks")]
            Transport::Single(servers, _) => {
                for mut r in servers {
                    w_u8(&mut r.wr, 0)?;
                    r.wr.flush()?;
                    drop(r.wr);
                    let st = r.child.wait()?;
                    ensure!(st.success(), "server exited with {st}");
                }
            }
#[cfg(feature = "ckks")]
            Transport::Dist(d) => {
                stats.worker_stats = d.coord.stats();
                d.coord.shutdown()?;
            }
            Transport::Shares(ss) => {
                let st = ss.shutdown()?;
                stats.bytes_up = st.bytes_up;
                stats.bytes_down = st.bytes_down;
                stats.worker_compute_critical_path_s = st.party_compute_max_s;
                stats.worker_compute_sum_s = st.party_compute_sum_s;
                stats.client_crypto_s = st.client_share_s;
                stats.secret_sharing = Some(st);
            }
        }
        stats.client_vm_hwm_bytes = read_self_vm_hwm_bytes();
        Ok(stats)
    }
}

/// Read this process's own peak resident set size (`VmHWM`) from `/proc/self/status` on Linux,
/// strictly excluding child worker processes.
pub fn read_self_vm_hwm_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                        return kb * 1024;
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

pub fn argmax(v: &[f64]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0 as u32).unwrap()
}

pub fn top_k(v: &[f64], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..v.len() as u32).collect();
    idx.sort_by(|a, b| v[*b as usize].partial_cmp(&v[*a as usize]).unwrap());
    idx.truncate(k);
    idx
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    pub position: usize,
    pub baseline_top1: String,
    pub encrypted_top1: String,
    pub top1_match: bool,
    pub top10_overlap: f64,
    pub max_abs_logit_err: f64,
    pub mean_abs_logit_err: f64,
}

pub fn compare(public: &PublicModel, base: &[f32], enc: &[f64], position: usize) -> Comparison {
    let b64: Vec<f64> = base.iter().map(|x| *x as f64).collect();
    let (tb, te) = (top_k(&b64, 10), top_k(enc, 10));
    let errs: Vec<f64> = b64.iter().zip(enc).map(|(a, b)| (a - b).abs()).collect();
    Comparison {
        position,
        baseline_top1: public.decode(&[tb[0]]),
        encrypted_top1: public.decode(&[te[0]]),
        top1_match: tb[0] == te[0],
        top10_overlap: tb.iter().filter(|x| te.contains(x)).count() as f64 / 10.0,
        max_abs_logit_err: errs.iter().cloned().fold(0.0, f64::max),
        mean_abs_logit_err: errs.iter().sum::<f64>() / errs.len() as f64,
    }
}
