//! Latent0 CKKS backend (experiment 2).
//!
//! Question: is cryptographically protected computation remotely practical for
//! Latent0? First step: one real projection layer.
//!
//! * `encrypt` (client, has the CKKS secret key): tokenize, take the LAST token's
//!   embedding, RMS-normalise it (no gain), CKKS-encrypt the 576-vector, and
//!   generate the public rotation (Galois) keys the server needs. Writes one
//!   `.latent0` file holding the ciphertext + public evaluation keys.
//! * `process` (server, NO secret key — there is no trusted helper process here):
//!   loads the public model, takes layer-0 `q_proj` with the RMSNorm gain folded
//!   in (`W diag(g)`, 576x576), and computes `Enc(W x)` homomorphically.
//! * `decrypt` (client): decrypts and decodes the 576 outputs.
//!
//! This is ONE linear layer, not a transformer: no attention, softmax, SiLU or
//! RMSNorm are evaluated under encryption.

#![cfg_attr(not(feature = "ckks"), allow(unused_imports))]
use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
#[cfg(feature = "ckks")]
use poulpy_blas::{
    api::{BlasEncodingOps, BlasMatVecOperandPreparedFactory, BlasMatVecOps},
    layouts::{
        BlasMatVecOperandAlloc, BlasMatVecOperandLayout, BlasVector, BlasVectorAlloc, BlasVectorLayout, BlasVectorShape,
        matvec_pt_galois_elements,
    },
};
#[cfg(feature = "ckks")]
use poulpy_ckks::prelude::*;
#[cfg(feature = "ckks")]
use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Base2K, Degree, GGLWELayout, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWESecretAlloc,
        GetAutomorphismKey, GetTensorKey, LWEInfos, Rank, TorusPrecision,
        prepared::{
            GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef, GLWESecretPrepared,
            GLWETensorKeyPreparedBackendRef,
        },
    },
};
#[cfg(feature = "ckks")]
use poulpy_cpu_portable::NTT4x30Portable as BE;
#[cfg(feature = "ckks")]
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, CyclotomicOrder, Module, ReaderFrom, ScratchOwned, WriterTo},
    source::Source,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "ckks")]
#[path = "dist_cli.rs"]
mod dist_cli;

// ------------------------------------------------------------------ parameters

/// Ring degree. 4096 complex slots.
#[cfg(feature = "ckks")]
const N: usize = 8192;
#[cfg(feature = "ckks")]
const SLOTS: usize = N / 2;
#[cfg(feature = "ckks")]
const BASE2K: usize = 52;
/// Fresh ciphertext torus width (≈ log2 Q).
#[cfg(feature = "ckks")]
const K: usize = 104;
/// Encoding precision of x.
#[cfg(feature = "ckks")]
const LOG_DELTA: usize = 40;
/// Encoding precision of the public matrix (consumed by the product).
#[cfg(feature = "ckks")]
const LOG_P: usize = 30;
/// The 576-vector is replicated every PERIOD slots (fewer diagonals => fewer rotations).
#[cfg(feature = "ckks")]
const PERIOD: usize = 1024;
/// Uniform ternary secret: each coefficient non-zero with probability 2/3.
#[cfg(feature = "ckks")]
const SECRET_NONZERO_PROB: f64 = 2.0 / 3.0;
#[cfg(feature = "ckks")]
const MAGIC_IN: &[u8; 8] = b"LATENT0C";
#[cfg(feature = "ckks")]
const MAGIC_OUT: &[u8; 8] = b"LATENT0D";
#[cfg(feature = "ckks")]
const VERSION: u16 = 1;
#[cfg(feature = "ckks")]
const LAYER: &str = "model.layers.0.self_attn.q_proj (input_layernorm gain folded in)";

#[cfg(feature = "ckks")]
type Atk = GLWEAutomorphismKeyPrepared<<BE as Backend>::OwnedBuf, BE>;
#[cfg(feature = "ckks")]
type Sk = GLWESecretPrepared<<BE as Backend>::OwnedBuf, BE>;

#[cfg(feature = "ckks")]
fn ct_layout(k: usize) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout { n: Degree(N as u32), base2k: Base2K(BASE2K as u32), k: TorusPrecision(k as u32), rank: Rank(1) },
        meta: GLWEPlaintextMeta { scale: Scale::Log(LOG_DELTA), slots: SlotsKind::Complex, log_sparsity: 0 },
    }
}

#[cfg(feature = "ckks")]
fn atk_layout() -> GLWEAutomorphismKeyLayout {
    GLWEAutomorphismKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        dnum: GGLWELayout::dnum_for_input(K.into(), BASE2K.into()),
        k_aux: (BASE2K + N.ilog2() as usize).into(),
        rank: Rank(1),
        k_digit: BASE2K.into(),
    }
}

#[cfg(feature = "ckks")]
fn shape(d: usize) -> BlasVectorShape {
    BlasVectorShape::new(d, d, 0, 1)
}

#[cfg(feature = "ckks")]
fn operand_layout(d: usize) -> BlasMatVecOperandLayout {
    BlasMatVecOperandLayout::new(SLOTS, shape(d), PERIOD, shape(d), PERIOD, BASE2K.into(), CoeffsMeta::from_delta_budget(LOG_P, 4))
        .with_optimal_bsgs()
}

#[cfg(feature = "ckks")]
fn slots_kind_str(s: SlotsKind) -> &'static str {
    match s {
        SlotsKind::Integer => "integer",
        SlotsKind::Real => "real",
        SlotsKind::Complex => "complex",
    }
}
#[cfg(feature = "ckks")]
fn slots_kind(s: &str) -> Result<SlotsKind> {
    Ok(match s {
        "integer" => SlotsKind::Integer,
        "real" => SlotsKind::Real,
        "complex" => SlotsKind::Complex,
        _ => bail!("bad slots kind"),
    })
}

/// Public evaluation keys as the server uses them.
#[cfg(feature = "ckks")]
struct Keys {
    atks: HashMap<i64, Atk>,
}
#[cfg(feature = "ckks")]
impl GetAutomorphismKey<BE> for Keys {
    fn lookup_automorphism_key(&self, p: i64, k: TorusPrecision) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.atks.lookup_automorphism_key(p, k)
    }
}
#[cfg(feature = "ckks")]
impl GetTensorKey<BE> for Keys {
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        unreachable!("a product by a public matrix never relinearizes")
    }
}

// ------------------------------------------------------------------ file format

#[cfg(feature = "ckks")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Header {
    kind: String,
    model_id: String,
    layer: String,
    scheme: String,
    ring_degree: usize,
    base2k: usize,
    ct_k: usize,
    log_delta: usize,
    log_sparsity: usize,
    slots: String,
    matrix_log_p: usize,
    period: usize,
    dim: usize,
    galois_elements: Vec<i64>,
}

#[cfg(feature = "ckks")]
fn write_section<W: Write>(w: &mut W, bytes: &[u8]) -> Result<()> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}
#[cfg(feature = "ckks")]
fn read_section<R: Read>(r: &mut R, max: usize) -> Result<Vec<u8>> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    let n = u64::from_le_bytes(b) as usize;
    ensure!(n <= max, "section too large");
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(v)
}
#[cfg(feature = "ckks")]
fn write_file(path: &Path, magic: &[u8; 8], h: &Header, sections: &[(i64, Vec<u8>)]) -> Result<u64> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(magic)?;
    f.write_all(&VERSION.to_le_bytes())?;
    let hj = serde_json::to_vec(h)?;
    f.write_all(&(hj.len() as u32).to_le_bytes())?;
    f.write_all(&hj)?;
    f.write_all(&(sections.len() as u32).to_le_bytes())?;
    for (tag, s) in sections {
        f.write_all(&tag.to_le_bytes())?;
        write_section(&mut f, s)?;
    }
    f.flush()?;
    Ok(std::fs::metadata(path)?.len())
}
#[cfg(feature = "ckks")]
fn read_file(path: &Path, magic: &[u8; 8]) -> Result<(Header, Vec<(i64, Vec<u8>)>)> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?);
    let mut m = [0u8; 8];
    f.read_exact(&mut m)?;
    ensure!(&m == magic, "not a Latent0 CKKS {} file", if magic == MAGIC_IN { "input" } else { "output" });
    let mut v = [0u8; 2];
    f.read_exact(&mut v)?;
    ensure!(u16::from_le_bytes(v) == VERSION, "unsupported version");
    let mut l = [0u8; 4];
    f.read_exact(&mut l)?;
    let hl = u32::from_le_bytes(l) as usize;
    ensure!(hl < 1 << 20, "bad header");
    let mut hb = vec![0u8; hl];
    f.read_exact(&mut hb)?;
    let h: Header = serde_json::from_slice(&hb)?;
    ensure!(h.ring_degree == N && h.base2k == BASE2K && h.period == PERIOD && h.matrix_log_p == LOG_P, "parameter mismatch");
    ensure!(h.dim == 576, "unexpected dimension");
    f.read_exact(&mut l)?;
    let n = u32::from_le_bytes(l) as usize;
    ensure!(n <= 4096, "too many sections");
    let mut secs = Vec::new();
    for _ in 0..n {
        let mut t = [0u8; 8];
        f.read_exact(&mut t)?;
        secs.push((i64::from_le_bytes(t), read_section(&mut f, 64 << 20)?));
    }
    let mut rest = Vec::new();
    f.read_to_end(&mut rest)?;
    ensure!(rest.is_empty(), "trailing bytes");
    Ok((h, secs))
}

// ------------------------------------------------------------------ client side

#[cfg(feature = "ckks")]
fn secret_path() -> PathBuf {
    std::env::var_os("LATENT0_CKKS_KEY").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".latent0/ckks-secret.seed"))
}

#[cfg(feature = "ckks")]
fn load_or_create_seed(path: &Path) -> Result<([u8; 32], bool)> {
    if let Ok(b) = std::fs::read(path) {
        ensure!(b.len() == 32, "bad CKKS secret seed file");
        let mut s = [0u8; 32];
        s.copy_from_slice(&b);
        return Ok((s, false));
    }
    let mut s = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut s);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)?.write_all(&s)?;
    Ok((s, true))
}

#[cfg(feature = "ckks")]
fn fresh_source() -> Source {
    let mut s = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut s);
    Source::new(s)
}

#[cfg(feature = "ckks")]
struct Client {
    module: Module<BE>,
    sk_raw: poulpy_core::layouts::BackendGLWESecret<BE>,
    sk: Sk,
    scratch: ScratchOwned<BE>,
}

#[cfg(feature = "ckks")]
impl Client {
    fn new(seed: [u8; 32]) -> Self {
        let module = Module::<BE>::new(N as u64);
        let mut xs = Source::new(seed);
        let mut sk_raw = module.glwe_secret_alloc_from_infos(&ct_layout(K));
        module.glwe_secret_fill_ternary_prob(&mut sk_raw, SECRET_NONZERO_PROB, &mut xs);
        let mut sk = module.glwe_secret_prepared_alloc_from_infos(&ct_layout(K));
        module.glwe_secret_prepare(&mut sk, &sk_raw);
        let tsk = poulpy_core::layouts::GLWETensorKeyLayout {
            n: N.into(),
            base2k: BASE2K.into(),
            dnum: GGLWELayout::dnum_for_input(K.into(), BASE2K.into()),
            k_aux: (BASE2K + N.ilog2() as usize).into(),
            rank: Rank(1),
            k_digit: BASE2K.into(),
        };
        let scratch = ScratchOwned::<BE>::alloc(module.ckks_all_ops_with_atk_tmp_bytes(&ct_layout(K), &ct_layout(K), &tsk, &atk_layout()));
        Self { module, sk_raw, sk, scratch }
    }

    /// Encrypt `x` (replicated every PERIOD slots) and generate the rotation keys.
    fn encrypt(&mut self, x: &[f64]) -> Result<(Header, Vec<u8>, Vec<(i64, Vec<u8>)>, f64, f64)> {
        let m = &self.module;
        let (mut xa, mut xe) = (fresh_source(), fresh_source());
        let t0 = Instant::now();
        let mut re = vec![0.0f64; SLOTS];
        for (e, v) in x.iter().enumerate() {
            for q in 0..SLOTS / PERIOD {
                re[e + q * PERIOD] = *v;
            }
        }
        let im = vec![0.0f64; SLOTS];
        let mut pt = m.ckks_plaintext_alloc_from_slots(m.ckks_max_slots(), BASE2K.into(), K.into());
        pt.set_meta(ct_layout(K).meta);
        m.ckks_encode_slots_host_into(&mut pt, &re, &im, &mut self.scratch.borrow())?;
        let mut ct = m.ckks_ciphertext_alloc(BASE2K.into(), K.into());
        m.ckks_encrypt_sk(&mut ct, &pt, &self.sk, &mut xe, &mut xa, &mut self.scratch.borrow())?;
        ct.set_log_sparsity((SLOTS / PERIOD).ilog2() as usize);
        let mut ctb = Vec::new();
        ct.write_to(&mut ctb)?;
        let enc_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let layout = operand_layout(x.len());
        let elements: Vec<i64> = matvec_pt_galois_elements(m.cyclotomic_order(), &layout).into_iter().collect();
        let mut keys = Vec::new();
        for &p in &elements {
            let mut atk = m.glwe_automorphism_key_alloc_from_infos(&atk_layout());
            m.glwe_automorphism_key_encrypt_sk(&mut atk, p, &self.sk_raw, &mut xe, &mut xa, &mut self.scratch.borrow());
            let mut b = Vec::new();
            atk.write_to(&mut b)?;
            keys.push((p, b));
        }
        let key_s = t1.elapsed().as_secs_f64();
        let meta = ct.meta();
        let h = Header {
            kind: "ckks-input".into(),
            model_id: crate::model_id(),
            layer: LAYER.into(),
            scheme: "CKKS (poulpy, bivariate torus representation), secret-key encryption".into(),
            ring_degree: N,
            base2k: BASE2K,
            ct_k: K,
            log_delta: ct.log_delta(),
            log_sparsity: meta.log_sparsity,
            slots: slots_kind_str(meta.slots).into(),
            matrix_log_p: LOG_P,
            period: PERIOD,
            dim: x.len(),
            galois_elements: elements,
        };
        Ok((h, ctb, keys, enc_s, key_s))
    }

    fn decrypt(&mut self, h: &Header, ctb: &[u8]) -> Result<Vec<f64>> {
        let m = &self.module;
        let mut ct = m.ckks_ciphertext_alloc(BASE2K.into(), h.ct_k.into());
        ct.read_from(&mut &ctb[..])?;
        ct.set_meta(GLWEPlaintextMeta { scale: Scale::Log(h.log_delta), slots: slots_kind(&h.slots)?, log_sparsity: h.log_sparsity });
        let mut pt = m.ckks_plaintext_alloc_from_infos(&ct);
        m.ckks_decrypt(&mut pt, &ct, &self.sk, &mut self.scratch.borrow())?;
        let (mut re, mut im) = (vec![0.0f64; SLOTS], vec![0.0f64; SLOTS]);
        m.ckks_decode_slots_host_into(&pt, &mut re, &mut im, &mut self.scratch.borrow())?;
        Ok(re[..h.dim].to_vec())
    }
}

/// Client preprocessing: last token embedding, RMS-normalised without the gain.
#[cfg(feature = "ckks")]
fn client_vector(public: &latent0::model::PublicModel, text: &str) -> Result<(Vec<f64>, usize)> {
    let ids = public.tokenize(text)?;
    let e = public.embed_ids(&ids[ids.len() - 1..])?;
    let d = public.transformer.cfg.hidden_size;
    let ones = candle_core::Tensor::ones(d, candle_core::DType::F32, &candle_core::Device::Cpu)?;
    let x = latent0::model::rms_norm(&e, &ones, public.transformer.cfg.rms_norm_eps)?;
    Ok((x.flatten_all()?.to_vec1::<f32>()?.into_iter().map(|v| v as f64).collect(), ids.len()))
}

/// The public matrix: W_q · diag(g) of layer 0 (576 x 576).
#[cfg(feature = "ckks")]
fn public_matrix(public: &latent0::model::PublicModel) -> Result<Vec<Vec<f32>>> {
    let l0 = &public.transformer.layers[0];
    Ok(l0.q.broadcast_mul(&l0.attn_norm.unsqueeze(0)?)?.to_vec2::<f32>()?)
}

// ------------------------------------------------------------------ server side

#[cfg(feature = "ckks")]
#[derive(Debug, Default, Serialize)]
struct ServerStats {
    load_keys_s: f64,
    encode_matrix_s: f64,
    matvec_s: f64,
    total_s: f64,
}

/// The untrusted server. Inputs: the public model and the client's file. No secret key.
#[cfg(feature = "ckks")]
fn server_process(public: &latent0::model::PublicModel, h: &Header, secs: &[(i64, Vec<u8>)]) -> Result<(Header, Vec<u8>, ServerStats)> {
    let t_all = Instant::now();
    ensure!(h.kind == "ckks-input", "not an input payload");
    ensure!(h.model_id == public.model_id, "model mismatch");
    let m = Module::<BE>::new(N as u64);
    let layout = operand_layout(h.dim);
    let want: Vec<i64> = matvec_pt_galois_elements(m.cyclotomic_order(), &layout).into_iter().collect();
    ensure!(want == h.galois_elements, "galois element set mismatch");
    let (_, ctb) = secs.first().context("missing ciphertext")?;
    let mut scratch = ScratchOwned::<BE>::alloc(m.glwe_automorphism_key_prepare_tmp_bytes(&atk_layout()));
    let t0 = Instant::now();
    let mut ct = m.ckks_ciphertext_alloc(BASE2K.into(), h.ct_k.into());
    ct.read_from(&mut &ctb[..])?;
    ct.set_meta(GLWEPlaintextMeta { scale: Scale::Log(h.log_delta), slots: slots_kind(&h.slots)?, log_sparsity: h.log_sparsity });
    let mut atks = HashMap::new();
    for (p, b) in &secs[1..] {
        let mut atk = m.glwe_automorphism_key_alloc_from_infos(&atk_layout());
        atk.read_from(&mut &b[..])?;
        let mut prep = m.glwe_automorphism_key_prepared_alloc_from_infos(&atk_layout());
        m.glwe_automorphism_key_prepare(&mut prep, &atk, &mut scratch.borrow());
        atks.insert(*p, prep);
    }
    ensure!(atks.len() == want.len(), "missing rotation keys");
    let load_keys_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let w = public_matrix(public)?;
    let mut op = m.blas_matvec_operand_alloc_from_infos(&layout);
    let mut s2 = ScratchOwned::<BE>::alloc(BlasEncodingOps::<_, f64>::blas_matvec_operand_encode_tmp_bytes(&m, &op));
    BlasEncodingOps::<_, f64>::blas_matvec_operand_encode(&m, &mut op, |r, c| w[r][c] as f64, &mut s2.borrow())?;
    let mut prep = m.blas_matvec_operand_prepared_alloc_from_infos(&layout);
    let mut s3 = ScratchOwned::<BE>::alloc(m.blas_matvec_operand_prepare_tmp_bytes(&layout));
    m.blas_matvec_operand_prepare(&mut prep, &op, &mut s3.borrow());
    let encode_matrix_s = t1.elapsed().as_secs_f64();

    let a = BlasVector::from_cts(vec![ct], shape(h.dim)).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let out_layout = CKKSLayout {
        glwe_layout: GLWELayout { k: TorusPrecision((h.ct_k - LOG_P) as u32), ..ct_layout(K).glwe_layout },
        meta: GLWEPlaintextMeta::default(),
    };
    let mut res = m.blas_vector_alloc_from_infos(&BlasVectorLayout::new(out_layout, shape(h.dim)));
    let keys = Keys { atks };
    let mut s4 = ScratchOwned::<BE>::alloc(m.blas_matvec_pt_tmp_bytes(&res, &prep, &a, &atk_layout()));
    let t2 = Instant::now();
    m.blas_matvec_pt(&mut res, &prep, &a, &keys, &mut s4.borrow())?;
    let matvec_s = t2.elapsed().as_secs_f64();

    let rct = &res.cts()[0];
    let mut out = Vec::new();
    rct.write_to(&mut out)?;
    let meta = rct.meta();
    let oh = Header {
        kind: "ckks-output".into(),
        ct_k: rct.k().as_usize(),
        log_delta: rct.log_delta(),
        log_sparsity: meta.log_sparsity,
        slots: slots_kind_str(meta.slots).into(),
        galois_elements: vec![],
        ..h.clone()
    };
    Ok((oh, out, ServerStats { load_keys_s, encode_matrix_s, matvec_s, total_s: t_all.elapsed().as_secs_f64() }))
}

// ------------------------------------------------------------------ CLI

#[derive(Parser)]
#[command(name = "latent0-ckks", about = "Latent0 CKKS backend: encrypted 576-vector x public layer-0 q_proj")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Build a compact zero-copy `q4_g32` `.l0mtp` native MTP speculative draft file from a single
    /// HuggingFace MTP safetensors shard (e.g. GLM-4.5-Air `model-00047-of-00047.safetensors`).
    BuildMtp {
        /// Path to the safetensors file containing the MTP layer weights.
        #[arg(long)]
        safetensors: PathBuf,
        /// Path to the model's HF `config.json`.
        #[arg(long)]
        config: PathBuf,
        /// Model ID recorded in the header (e.g. `zai-org/GLM-4.5-Air`).
        #[arg(long)]
        model_id: String,
        /// Output `.l0mtp` path.
        #[arg(long, short)]
        output: PathBuf,
    },
    #[cfg(feature = "ckks")]
    /// [client] Encrypt the normalised last-token embedding of TEXT (stdin if omitted).
    Encrypt {
        text: Option<String>,
        #[arg(long, short, default_value = "input.latent0")]
        output: PathBuf,
        /// Experiment 4: split x into this many independently encrypted column partitions.
        #[arg(long)]
        workers: Option<usize>,
    },
    #[cfg(feature = "ckks")]
    /// [server, no secret key] Homomorphically apply the public 576x576 projection.
    /// Partitioned payloads run on a coordinator + isolated worker processes.
    Process {
        input: PathBuf,
        output: PathBuf,
        /// Number of local worker processes to spawn (default: partitions in the payload).
        #[arg(long)]
        spawn: Option<usize>,
        /// Instead of spawning, wait for this many externally started workers (`worker --local`).
        #[arg(long, default_value_t = 0)]
        external: usize,
        /// Simulated one-way network latency per message, ms.
        #[arg(long, default_value_t = 0)]
        latency_ms: u64,
        /// Run every partial product on two different workers and compare results.
        #[arg(long)]
        redundant: bool,
        /// rayon threads per spawned worker (0 = library default).
        #[arg(long, default_value_t = 0)]
        threads_per_worker: usize,
        /// Write every byte sent to each worker into this directory (security tests).
        #[arg(long)]
        transcript_dir: Option<PathBuf>,
    },
    #[cfg(feature = "ckks")]
    /// [worker, untrusted] Pull jobs from a local coordinator.
    Worker {
        #[arg(long)]
        id: String,
        /// Use the default local coordinator socket (.latent0/run/coordinator.sock).
        #[arg(long)]
        local: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Security tests only: wrong | drop | replay | replay-relabel | slow
        #[arg(long)]
        malicious: Option<String>,
        /// Budget for cached encoded matrix slices (MB).
        #[arg(long, default_value_t = 3000)]
        cache_mb: usize,
        #[arg(long, default_value_t = 120)]
        connect_timeout_s: u64,
    },
    #[cfg(feature = "ckks")]
    /// Experiment 4 benchmark: 1,2,3,5,10 workers, simulated latency, writes results/distributed.{json,md}.
    BenchmarkDistributed {
        /// Only "ckks" is distributed in this experiment (secret sharing: `benchmark-ss` / `benchmark-final`).
        #[arg(long, default_value = "ckks")]
        backend: String,
        #[arg(long, value_delimiter = ',', default_value = "1,2,3,5,10")]
        workers: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_value = "0,10,50,100")]
        latency_ms: Vec<u64>,
        #[arg(long, default_value_t = 1)]
        threads_per_worker: usize,
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
    #[cfg(feature = "ckks")]
    /// Experiment 5 benchmark: secret-sharing tier, full model, latency sweep -> results/ss.{json,md}
    BenchmarkSs {
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 8)]
        generate: usize,
    },
    #[cfg(feature = "ckks")]
    /// Speculative decoding on the secret-sharing tier (local plaintext draft model).
    Speculative {
        text: String,
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        draft: String,
        #[arg(long, default_value_t = 4)]
        k: usize,
        #[arg(long, default_value_t = 24)]
        tokens: usize,
        #[arg(long, default_value_t = 2)]
        parties: usize,
        #[arg(long)]
        mac: bool,
        #[arg(long)]
        freivalds: bool,
        /// Shamir threshold (default additive)
        #[arg(long)]
        threshold: Option<usize>,
        #[arg(long, default_value_t = 0)]
        latency_ms: u64,
        /// Disable the draft model (plain greedy, for comparison).
        #[arg(long)]
        no_draft: bool,
    },
    #[cfg(feature = "ckks")]
    /// Recommended production configuration benchmark -> results/final.{json,md}
    BenchmarkFinal {
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 16)]
        tokens: usize,
    },
    /// Phase 8: additive secret sharing MPC on the same projection + one Beaver multiplication.
    Mpc {
        #[arg(long, default_value_t = 3)]
        parties: usize,
        #[arg(long, default_value = "The capital of Finland is")]
        text: String,
        #[arg(long)]
        report: bool,
    },
    /// Phase 15–17 compact cryptographic representation & 10–20× activation compression benchmark.
    CompactBench {
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
        #[arg(long, default_value = "results/activation_compression.md")]
        out: PathBuf,
    },
    /// [MPC party, internal]
    #[command(hide = true)]
    MpcParty {
        #[arg(long)]
        id: usize,
    },
    #[cfg(feature = "ckks")]
    /// [client] Decrypt the projected vector. With --reference TEXT, compare against plaintext.
    Decrypt {
        input: PathBuf,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long)]
        reference: Option<String>,
    },
    /// FULL MODEL: client-aided encrypted inference of all 30 layers + LM head.
    /// Spawns the server as a separate process that never gets the secret key.
    Generate {
        /// Prompt text. If omitted, read the prompt from stdin.
        text: Option<String>,
        /// Tokens to generate greedily (1 = next-token prediction only).
        #[arg(long, default_value_t = 1)]
        max_new_tokens: usize,
        /// Write results/ckks_full.{json,md}.
        #[arg(long)]
        report: bool,
        /// Emit generated text deltas as flushed JSONL records on stdout.
        #[arg(long)]
        stream_jsonl: bool,
        /// Distribute every weight product over this many isolated worker processes (0 = single server).
        #[arg(long, default_value_t = 0)]
        workers: usize,
        #[arg(long, default_value_t = 0)]
        threads_per_worker: usize,
        #[arg(long, default_value_t = 0)]
        latency_ms: u64,
        /// Experiment 5: use additive secret sharing over this many parties instead of CKKS.
        #[arg(long, default_value_t = 0)]
        shares: usize,
        /// With --shares: enable the linear MAC integrity check (2x worker compute).
        #[arg(long)]
        mac: bool,
        /// With --shares: verify each round with a secret Freivalds projection (1x worker compute).
        #[arg(long)]
        freivalds: bool,
        /// With --shares: Shamir threshold t (privacy vs t colluders, tolerates n-t-1 stragglers). Default: additive n-of-n.
        #[arg(long)]
        threshold: Option<usize>,
        /// With --shares: make party i malicious, e.g. "0:tamper".
        #[arg(long)]
        malicious: Option<String>,
        /// With --shares: use the 4-rounds-per-layer protocol instead of the fused 2-round one.
        #[arg(long)]
        unfused: bool,
        /// Split the model into this many pieces (layer ranges): each CKKS server / each
        /// secret-sharing party becomes N worker processes, each holding one piece.
        #[arg(long, default_value_t = 1)]
        shards: usize,
        /// Demo of run-time re-assignment: after the prefill, tell the workers to load these
        /// pieces instead, e.g. "0:4,4:31" (end = num_layers+1 includes the LM head).
        #[arg(long)]
        reassign: Option<String>,
        /// Experiment 6: workers start without model files, fetch registry-signed shards from
        /// the CDN, return signed receipts; every round is verified against the registry.
        #[arg(long)]
        verified: bool,
        /// Use a registered remote worker: `ws-url=64-hex-character-key` (repeat for every party/shard).
        #[arg(long = "worker-endpoint")]
        worker_endpoints: Vec<String>,
        /// Remote replacement worker, used in order after a pinned endpoint is retired.
        #[arg(long = "replacement-endpoint")]
        replacement_endpoints: Vec<String>,
        /// Coordinator API origin, pinned before sending the bearer token to relay endpoints.
        #[arg(long)]
        coordinator_url: Option<String>,
    },
    /// Long-lived verified inference client/verifier for the API: verifies the signed kernel
    /// once, then serves generation requests on a Unix socket (`--socket`) or multi-model TCP
    /// listener (`--listen HOST:PORT`).
    ServeClient {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        listen: Option<String>,
    },
    /// Experiment 6: the coordinator's model registry.
    Registry {
        #[command(subcommand)]
        cmd: RegistryCmd,
    },
    /// S4: resource-aware model lifecycle (estimate, fetch, register, status, cleanup).
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// [secret-sharing party, internal]
    #[command(hide = true)]
    SsParty {
        #[arg(long)]
        id: usize,
        #[arg(long)]
        malicious: Option<String>,
    },
    #[cfg(feature = "ckks")]
    /// [server, internal] Untrusted server for `generate`; talks over stdin/stdout.
    #[command(hide = true)]
    Serve,
    #[cfg(feature = "ckks")]
    /// Measure everything for several prompts and write results/ckks.{json,md}.
    Benchmark {
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
}

fn human(b: u64) -> String {
    let f = b as f64;
    if f >= 1e6 { format!("{:.1} MB", f / 1e6) } else { format!("{:.1} KB", f / 1e3) }
}

#[derive(Subcommand, Debug)]
enum RegistryCmd {
    /// Quantise a model exactly as the party kernel does, cut it into shards close to
    /// `--max-shard-bytes`, write them content-addressed to the CDN directory and sign the manifest.
    Register {
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
        /// target (maximum) shard size; tensors larger than this are split into row blocks
        #[arg(long, default_value_t = 16 << 20)]
        max_shard_bytes: usize,
        /// alternative cuts: op | layer | rows:K | cols:K (overrides --max-shard-bytes)
        #[arg(long)]
        granularity: Option<String>,
        #[arg(long)]
        unfused: bool,
        /// quantize weights using packed grouped INT4 (q4_g128; implies --unfused)
        #[arg(long)]
        q4: bool,
    },
    /// Verify a registered manifest and every shard on the CDN against it.
    Verify {
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
        #[arg(long)]
        unfused: bool,
        /// verify the packed grouped INT4 (q4_g128; implies --unfused) alias
        #[arg(long)]
        q4: bool,
    },
    /// Backfill signed `client-lite` bundle (zero client embed_tokens + raw BF16 worker embed blob)
    /// and signed `verifier-meta` (with per-tensor weight fingerprints) for an already-registered model.
    BackfillLite {
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
        #[arg(long)]
        unfused: bool,
        #[arg(long)]
        q4: bool,
        /// skip regenerating verifier-meta (only backfill client-lite + raw BF16 embed blob)
        #[arg(long)]
        skip_meta: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Estimate RAM/disk from config.json only and decide whether a configuration fits.
    Plan {
        model: String,
        #[arg(long, default_value_t = 3)]
        workers: u64,
        #[arg(long, default_value_t = 1)]
        sessions: u64,
        #[arg(long, default_value_t = 2048)]
        ctx_tokens: u64,
        /// co-located parties map one shared shard store (single-host benchmarking mode)
        #[arg(long)]
        shared_pages: bool,
    },
    /// Download (config first, size-checked) and record the artifacts in the manifest.
    Fetch {
        model: String,
        /// refuse downloads larger than this (GiB)
        #[arg(long, default_value_t = 20.0)]
        max_download_gib: f64,
    },
    /// Register the signed kernel (fused if it fits, else unfused) and record its digest.
    Register {
        model: String,
        #[arg(long)]
        unfused: bool,
    },
    /// Print the artifact manifest.
    Status,
    /// Remove the model's disposable artifacts (downloaded snapshot, manifests, orphan shards).
    Cleanup {
        model: String,
        #[arg(long)]
        dry_run: bool,
    },
}

#[cfg(feature = "ckks")]
#[derive(Debug, Serialize)]
struct Errors {
    max_abs_err_vs_f64: f64,
    mean_abs_err_vs_f64: f64,
    max_rel_err_vs_f64: f64,
    max_abs_err_vs_f32_plaintext: f64,
    output_max_abs: f64,
}

#[cfg(feature = "ckks")]
fn errors(have: &[f64], x: &[f64], w: &[Vec<f32>]) -> Errors {
    let d = x.len();
    let want64: Vec<f64> = (0..d).map(|r| (0..d).map(|c| w[r][c] as f64 * x[c]).sum()).collect();
    let want32: Vec<f64> = (0..d)
        .map(|r| (0..d).map(|c| w[r][c] * x[c] as f32).sum::<f32>() as f64)
        .collect();
    let mx = want64.iter().fold(0f64, |a, b| a.max(b.abs()));
    Errors {
        max_abs_err_vs_f64: have.iter().zip(&want64).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max),
        mean_abs_err_vs_f64: have.iter().zip(&want64).map(|(a, b)| (a - b).abs()).sum::<f64>() / d as f64,
        max_rel_err_vs_f64: have.iter().zip(&want64).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / mx,
        max_abs_err_vs_f32_plaintext: have.iter().zip(&want32).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max),
        output_max_abs: mx,
    }
}

/// Run the engine CLI with explicit arguments (`args[0]` is the program name).
pub fn main_with_args<I, T>(args: I) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = Cli::parse_from(args);
    match cli.cmd {
        Cmd::BuildMtp { safetensors, config, model_id, output } => {
            crate::mtp_draft::MtpDraft::build_from_safetensors(
                &safetensors,
                &config,
                &model_id,
                &output,
            )?;
        }
        #[cfg(feature = "ckks")]
        Cmd::Encrypt { text, output, workers: Some(p) } => dist_cli::encrypt(text, &output, p)?,
        #[cfg(feature = "ckks")]
        Cmd::Encrypt { text, output, workers: None } => {
            let text = match text {
                Some(t) => t,
                None => {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s.trim_end_matches(['\n', '\r']).to_string()
                }
            };
            println!("Latent0 Encrypt (CKKS backend)\n");
            let public = latent0::model::load_public_model(&crate::model_id())?;
            let (x, ntok) = client_vector(&public, &text)?;
            let (seed, created) = load_or_create_seed(&secret_path())?;
            if created {
                println!("Generated CKKS secret key seed: {} (mode 0600)", secret_path().display());
            }
            let mut c = Client::new(seed);
            let (h, ctb, keys, enc_s, key_s) = c.encrypt(&x)?;
            let kb: usize = keys.iter().map(|k| k.1.len()).sum();
            let mut secs = vec![(0i64, ctb.clone())];
            secs.extend(keys);
            let size = write_file(&output, MAGIC_IN, &h, &secs)?;
            println!("Input tokens: {ntok} (only the last token's normalised embedding is encrypted)");
            println!("Scheme: CKKS, N={N}, log2 Q={K}, scale 2^{LOG_DELTA}, uniform ternary secret");
            println!("Ciphertext: {} | public rotation keys: {} x = {}", human(ctb.len() as u64), h.galois_elements.len(), human(kb as u64));
            println!("Encrypt: {:.0} ms | key generation: {:.0} ms", enc_s * 1e3, key_s * 1e3);
            println!("Payload size: {}\n\nWritten: {}", human(size), output.display());
        }
        #[cfg(feature = "ckks")]
        Cmd::Process { input, output, spawn, external, latency_ms, redundant, threads_per_worker, transcript_dir }
            if dist_cli::is_partitioned(&input) =>
        {
            dist_cli::process(&input, &output, spawn, external, latency_ms, redundant, threads_per_worker, transcript_dir)?
        }
        #[cfg(feature = "ckks")]
        Cmd::Process { input, output, .. } => {
            println!("Latent0 Processor (CKKS backend)\n");
            println!("Model: SmolLM2-135M-Instruct, layer: {LAYER}");
            println!("Device: CPU (poulpy portable NTT backend, single thread)");
            println!("Secret key available to processor: no (only public rotation keys are in the payload)\n");
            let t = Instant::now();
            let public = latent0::model::load_public_model(&crate::model_id())?;
            let load_s = t.elapsed().as_secs_f64();
            let (h, secs) = read_file(&input, MAGIC_IN)?;
            let (oh, out, st) = server_process(&public, &h, &secs)?;
            let size = write_file(&output, MAGIC_OUT, &oh, &[(0, out)])?;
            println!("Model loading: {:.0} ms", load_s * 1e3);
            println!("Deserialize + prepare {} rotation keys: {:.0} ms", h.galois_elements.len(), st.load_keys_s * 1e3);
            println!("Encode public 576x576 matrix: {:.0} ms", st.encode_matrix_s * 1e3);
            println!("Homomorphic matrix-vector product: {:.0} ms", st.matvec_s * 1e3);
            println!("\nInput: {} ({})\nOutput: {} ({})", input.display(), human(std::fs::metadata(&input)?.len()), output.display(), human(size));
            println!("\nComplete.");
        }
        #[cfg(feature = "ckks")]
        Cmd::Decrypt { input, output, reference } if dist_cli::is_distributed_output(&input) => {
            dist_cli::decrypt(&input, output, reference)?
        }
        #[cfg(feature = "ckks")]
        Cmd::Decrypt { input, output, reference } => {
            println!("Latent0 Decrypt (CKKS backend)\n");
            let (h, secs) = read_file(&input, MAGIC_OUT)?;
            ensure!(h.kind == "ckks-output", "not an output payload");
            let (seed, _) = load_or_create_seed(&secret_path())?;
            let mut c = Client::new(seed);
            let y = c.decrypt(&h, &secs[0].1)?;
            println!("Recovered y = W_q·diag(g)·x  ({} values, layer-0 query projection of the last token)", y.len());
            println!("First 8: {:?}", y.iter().take(8).map(|v| format!("{v:.5}")).collect::<Vec<_>>());
            println!("‖y‖₂ = {:.5}", y.iter().map(|v| v * v).sum::<f64>().sqrt());
            if let Some(text) = reference {
                let public = latent0::model::load_public_model(&crate::model_id())?;
                let (x, _) = client_vector(&public, &text)?;
                let e = errors(&y, &x, &public_matrix(&public)?);
                println!("\nAgainst plaintext computation of the same layer:\n{e:#?}");
            }
            if let Some(o) = output {
                std::fs::write(&o, y.iter().map(|v| format!("{v}\n")).collect::<String>())?;
                println!("\nWritten: {}", o.display());
            }
            println!("\n(one encrypted linear layer only — this is not a next-token prediction)");
        }
        #[cfg(feature = "ckks")]
        Cmd::Benchmark { out_dir } => benchmark(&out_dir)?,
        #[cfg(feature = "ckks")]
        Cmd::Serve => crate::full::serve()?,
        Cmd::Registry { cmd } => registry_cmd(cmd)?,
        Cmd::Models { cmd } => models_cmd(cmd)?,
        Cmd::Generate { text, max_new_tokens, report, stream_jsonl, workers, threads_per_worker, latency_ms, shares, mac, freivalds, threshold, malicious, unfused, shards, reassign, verified, worker_endpoints, replacement_endpoints, coordinator_url } => {
            let text = match text {
                Some(text) => text,
                None => {
                    let mut text = String::new();
                    std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)?;
                    anyhow::ensure!(!text.trim().is_empty(), "prompt text or stdin is required");
                    text
                }
            };
            if let Some(url) = coordinator_url {
                validate_coordinator_url(&url)?;
                unsafe { std::env::set_var("LATENT0_COORDINATOR_URL", url.trim_end_matches('/')) };
            }
            if verified {
                anyhow::ensure!(shares > 0, "--verified applies to the secret-sharing tier (--shares N)");
                unsafe { std::env::set_var("LATENT0_VERIFIED", "1") };
            }
            if unfused {
                unsafe { std::env::set_var("LATENT0_SS_UNFUSED", "1") };
            }
            if shards > 1 {
                unsafe { std::env::set_var("LATENT0_SHARDS", shards.to_string()) };
            }
            *REASSIGN.lock().unwrap() = reassign;
            *THRESHOLD.lock().unwrap() = threshold;
            FREIVALDS.store(freivalds, std::sync::atomic::Ordering::SeqCst);
            FUSED.store(!unfused, std::sync::atomic::Ordering::SeqCst);
            let mal: Vec<(usize, String)> = malicious
                .iter()
                .filter_map(|m| m.split_once(':').map(|(a, b)| (a.parse().unwrap_or(0), b.to_string())))
                .collect();
            generate(&text, max_new_tokens, report, stream_jsonl, workers, threads_per_worker, latency_ms, shares, mac, &mal, verified, worker_endpoints, replacement_endpoints)?
        }
        Cmd::ServeClient { socket, listen } => match (listen, socket) {
            (Some(addr), _) => crate::daemon::serve_tcp(&addr)?,
            #[cfg(unix)]
            (None, Some(sock)) => crate::daemon::serve(&sock)?,
            #[cfg(not(unix))]
            (None, Some(_)) => bail!("Unix socket serving is unavailable on this platform; use --listen"),
            (None, None) => bail!("serve-client requires --socket PATH or --listen HOST:PORT"),
        },
        Cmd::SsParty { id, malicious } => crate::ss::party_main(id, malicious)?,
        #[cfg(feature = "ckks")]
        Cmd::Worker { id, local, socket, malicious, cache_mb, connect_timeout_s } => {
            let socket = match (socket, local) {
                (Some(s), _) => s,
                (None, true) => crate::dist::default_socket(),
                (None, false) => bail!("give --local or --socket PATH"),
            };
            crate::dist::worker_main(crate::dist::WorkerOpts {
                id,
                socket,
                connect_timeout: std::time::Duration::from_secs(connect_timeout_s),
                malicious,
                cache_mb,
            })?
        }
        #[cfg(feature = "ckks")]
        Cmd::BenchmarkDistributed { backend, workers, latency_ms, threads_per_worker, out_dir } => {
            anyhow::ensure!(backend == "ckks", "benchmark-distributed supports --backend ckks (use benchmark-ss / benchmark-final for secret sharing)");
            dist_cli::benchmark(&workers, &latency_ms, threads_per_worker, &out_dir)?
        }
        Cmd::Mpc { parties, text, report } => {
            let r = crate::mpc::run_demo(&text, parties)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
            if report {
                std::fs::create_dir_all("results")?;
                std::fs::write(format!("results/mpc_{parties}.json"), serde_json::to_string_pretty(&r)?)?;
            }
        }
        Cmd::CompactBench { model, out } => {
            let report = crate::compact_wire::run_real_model_compression_bench(&model, &out)?;
            println!("{report}");
        }
        #[cfg(feature = "ckks")]
        Cmd::BenchmarkSs { out_dir, generate } => dist_cli::benchmark_ss(&out_dir, generate)?,
        #[cfg(feature = "ckks")]
        Cmd::Speculative { text, draft, k, tokens, parties, mac, freivalds, threshold, latency_ms, no_draft } => {
            dist_cli::speculative(&text, &draft, k, tokens, parties, mac, freivalds, threshold, latency_ms, no_draft)?
        }
        #[cfg(feature = "ckks")]
        Cmd::BenchmarkFinal { out_dir, tokens } => dist_cli::benchmark_final(&out_dir, tokens)?,
        Cmd::MpcParty { id } => crate::mpc::party_main(id)?,
    }
    Ok(())
}

#[cfg(feature = "ckks")]
#[derive(Serialize)]
struct BenchCase {
    prompt: String,
    tokens: usize,
    client_encrypt_ms: f64,
    client_keygen_ms: f64,
    ciphertext_bytes: usize,
    rotation_keys: usize,
    rotation_key_bytes: usize,
    input_file_bytes: u64,
    output_file_bytes: u64,
    server_key_prepare_ms: f64,
    server_matrix_encode_ms: f64,
    server_matvec_ms: f64,
    server_total_ms: f64,
    client_decrypt_ms: f64,
    plaintext_matvec_ms: f64,
    errors: Errors,
}

#[cfg(feature = "ckks")]
fn benchmark(out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir.join("tmp"))?;
    let public = latent0::model::load_public_model(&crate::model_id())?;
    let w = public_matrix(&public)?;
    let mut seed = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
    let mut c = Client::new(seed);
    let mut cases = Vec::new();
    for text in ["The capital of Finland is", "Explain why the sky appears blue.", "A customer has a balance of 85000 euros."] {
        let (x, ntok) = client_vector(&public, text)?;
        let (h, ctb, keys, enc_s, key_s) = c.encrypt(&x)?;
        let kb: usize = keys.iter().map(|k| k.1.len()).sum();
        let nkeys = keys.len();
        let mut secs = vec![(0i64, ctb.clone())];
        secs.extend(keys);
        let inp = out_dir.join("tmp/ckks-in.latent0");
        let outp = out_dir.join("tmp/ckks-out.latent0");
        let in_size = write_file(&inp, MAGIC_IN, &h, &secs)?;
        let (h2, secs2) = read_file(&inp, MAGIC_IN)?;
        let (oh, out, st) = server_process(&public, &h2, &secs2)?;
        let out_size = write_file(&outp, MAGIC_OUT, &oh, &[(0, out)])?;
        let (h3, secs3) = read_file(&outp, MAGIC_OUT)?;
        let t = Instant::now();
        let y = c.decrypt(&h3, &secs3[0].1)?;
        let dec_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..100 {
            for r in 0..576 {
                acc += (0..576).map(|k| w[r][k] * x[k] as f32).sum::<f32>();
            }
        }
        std::hint::black_box(acc);
        let plain_ms = t.elapsed().as_secs_f64() * 1e3 / 100.0;
        let e = errors(&y, &x, &w);
        println!(
            "{text:<45} matvec {:>5.0} ms (plaintext {:.3} ms) | ct {} + keys {} | max abs err {:.2e} (rel {:.2e})",
            st.matvec_s * 1e3, plain_ms, human(ctb.len() as u64), human(kb as u64), e.max_abs_err_vs_f64, e.max_rel_err_vs_f64
        );
        cases.push(BenchCase {
            prompt: text.into(),
            tokens: ntok,
            client_encrypt_ms: enc_s * 1e3,
            client_keygen_ms: key_s * 1e3,
            ciphertext_bytes: ctb.len(),
            rotation_keys: nkeys,
            rotation_key_bytes: kb,
            input_file_bytes: in_size,
            output_file_bytes: out_size,
            server_key_prepare_ms: st.load_keys_s * 1e3,
            server_matrix_encode_ms: st.encode_matrix_s * 1e3,
            server_matvec_ms: st.matvec_s * 1e3,
            server_total_ms: st.total_s * 1e3,
            client_decrypt_ms: dec_s * 1e3,
            plaintext_matvec_ms: plain_ms,
            errors: e,
        });
        let _ = std::fs::remove_file(&inp);
        let _ = std::fs::remove_file(&outp);
    }
    let _ = std::fs::remove_dir(out_dir.join("tmp"));
    let report = serde_json::json!({
        "parameters": {"ring_degree": N, "slots": SLOTS, "log2_q": K, "base2k": BASE2K, "key_aux_bits": BASE2K + N.ilog2() as usize,
                        "log_delta": LOG_DELTA, "matrix_log_p": LOG_P, "period": PERIOD, "secret": "uniform ternary (p_nonzero = 2/3)",
                        "backend": "poulpy NTT4x30Portable (single-threaded, no AVX)"},
        "layer": LAYER,
        "cases": cases,
    });
    std::fs::write(out_dir.join("ckks.json"), serde_json::to_string_pretty(&report)?)?;
    let mut md = String::from("# Latent0 CKKS benchmark (generated by `latent0-ckks benchmark`)\n\n");
    md += &format!("Encrypted 576-vector × public `{LAYER}` (576×576). CKKS N={N}, log2 Q={K} (+{} key aux bits), scale 2^{LOG_DELTA}, matrix scale 2^{LOG_P}, poulpy portable backend, 1 thread.\n\n", BASE2K + N.ilog2() as usize);
    md += "| prompt | ciphertext | rotation keys | input file | output file | client keygen | client encrypt | server key prep | server matrix encode | **server matvec** | plaintext matvec | client decrypt | max abs err | max rel err |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for c in &cases {
        md += &format!(
            "| {} | {} | {} keys, {} | {} | {} | {:.0} ms | {:.0} ms | {:.0} ms | {:.0} ms | **{:.0} ms** | {:.3} ms | {:.0} ms | {:.2e} | {:.2e} |\n",
            c.prompt, human(c.ciphertext_bytes as u64), c.rotation_keys, human(c.rotation_key_bytes as u64), human(c.input_file_bytes),
            human(c.output_file_bytes), c.client_keygen_ms, c.client_encrypt_ms, c.server_key_prepare_ms, c.server_matrix_encode_ms,
            c.server_matvec_ms, c.plaintext_matvec_ms, c.client_decrypt_ms, c.errors.max_abs_err_vs_f64, c.errors.max_rel_err_vs_f64
        );
    }
    std::fs::write(out_dir.join("ckks.md"), md)?;
    println!("\nWritten: {0}/ckks.json, {0}/ckks.md", out_dir.display());
    Ok(())
}

fn models_cmd(cmd: ModelsCmd) -> Result<()> {
    use crate::models;
    let reg = crate::registry::default_dir();
    match cmd {
        ModelsCmd::Plan { model, workers, sessions, ctx_tokens, shared_pages } => {
            let api = hf_hub::api::sync::Api::new()?;
            let cfgp = api.model(model.clone()).get("config.json")?;
            let cfg: latent0::model::Config = serde_json::from_slice(&std::fs::read(cfgp)?)?;
            cfg.validate()?;
            let budget = models::Budget::from_host(Path::new("."));
            let have_source = models::hf_repo_dir(&model)?.join("snapshots").exists();
            let p = models::plan(&model, &cfg, &budget, workers, sessions, ctx_tokens, have_source, false, shared_pages);
            for r in &p.reasons {
                eprintln!("{r}");
            }
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({"plan": p, "budget": budget}))?);
        }
        ModelsCmd::Fetch { model, max_download_gib } => {
            let budget = models::Budget::from_host(Path::new("."));
            let t = Instant::now();
            let (_, e) = models::fetch(&model, (max_download_gib * (1u64 << 30) as f64) as u64, &budget)?;
            println!("fetched {model} in {:.1}s (≈{:.2} GiB source)", t.elapsed().as_secs_f64(), e.source_disk_bytes as f64 / (1u64 << 30) as f64);
        }
        ModelsCmd::Register { model, unfused } => {
            let budget = models::Budget::from_host(Path::new("."));
            let files = latent0::model::fetch_model_files(&model)?;
            let cfg = latent0::model::load_config(&files)?;
            let e = models::estimate(&cfg, !unfused, false);
            // LATENT0_REGISTER_IGNORE_RAM_ESTIMATE=1: the formula is conservative; measure instead
            anyhow::ensure!(std::env::var("LATENT0_REGISTER_IGNORE_RAM_ESTIMATE").is_ok_and(|v| v == "1") || e.register_peak_ram_bytes <= budget.ram_bytes, "registration needs ≈{:.2} GiB RAM; budget {:.2} GiB", e.register_peak_ram_bytes as f64 / (1u64 << 30) as f64, budget.ram_bytes as f64 / (1u64 << 30) as f64);
            anyhow::ensure!(e.cdn_disk_bytes <= budget.disk_bytes, "kernel needs ≈{:.2} GiB disk; budget {:.2} GiB", e.cdn_disk_bytes as f64 / (1u64 << 30) as f64, budget.disk_bytes as f64 / (1u64 << 30) as f64);
            let store = crate::registry::Store::open(&reg)?;
            let sk = crate::registry::load_or_create_signing_key(&crate::registry::signing_key_path())?;
            unsafe { std::env::set_var("LATENT0_MODEL", &model) };
            let r = crate::registry::register(&store, &model, !unfused, false, &format!("max:{}", 16 << 20), &sk)?;
            let mp = models::manifest_path();
            let mut m = models::Manifest::load(&mp)?;
            let a = m.entry(&model);
            if !a.registry_digests.contains(&r.model_digest) {
                a.registry_digests.push(r.model_digest.clone());
            }
            a.disposable = true;
            m.save(&mp)?;
            println!("registered {model} as {} ({:.1} MB kernel, estimate {:.1} MB)", r.model_digest, r.kernel_bytes as f64 / 1e6, e.kernel_bytes as f64 / 1e6);
        }
        ModelsCmd::Status => println!("{}", serde_json::to_string_pretty(&models::Manifest::load(&models::manifest_path())?)?),
        ModelsCmd::Cleanup { model, dry_run } => {
            let r = models::cleanup(&model, &reg, dry_run)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
    }
    Ok(())
}

fn registry_cmd(cmd: RegistryCmd) -> Result<()> {
    use crate::registry;
    match cmd {
        RegistryCmd::Register { model, max_shard_bytes, granularity, unfused, q4 } => {
            if q4 {
                unsafe { std::env::set_var("LATENT0_SS_Q4", "1") };
            }
            let unfused = unfused || q4;
            let store = registry::Store::open(registry::default_dir())?;
            let sk = registry::load_or_create_signing_key(&registry::signing_key_path())?;
            let g = granularity.unwrap_or_else(|| format!("max:{max_shard_bytes}"));
            let r = registry::register(&store, &model, !unfused, std::env::var_os("LATENT0_SS_I32").is_some(), &g, &sk)?;
            let v = store.load_verified(&r.model_digest)?;
            let sizes: Vec<u64> = v.m.body.shards.iter().map(|s| s.payload_bytes).collect();
            println!("Registered {} as {}", r.alias, r.model_digest);
            println!("  revision {} | {} kernel tensors | {} shards ({}), {:.1} MB kernel bytes ({:.1} MB new on the CDN)", v.m.body.model.revision, r.tensors, r.shards, g, r.kernel_bytes as f64 / 1e6, r.new_shard_bytes as f64 / 1e6);
            println!("  shard size min/mean/max: {:.2} / {:.2} / {:.2} MB", *sizes.iter().min().unwrap() as f64 / 1e6, sizes.iter().sum::<u64>() as f64 / sizes.len() as f64 / 1e6, *sizes.iter().max().unwrap() as f64 / 1e6);
            println!("  execution plan {} | signed by key {} (Ed25519)", v.m.body.execution_plan_digest, v.m.body.signing.key_id);
            println!("  prepared in {:.1}s (source hashing {:.1}s) | CDN: {}", r.prepare_s, r.source_hash_s, store.cdn_url());
            println!("{}", serde_json::to_string(&r)?);
        }
        RegistryCmd::Verify { model, unfused, q4 } => {
            if q4 {
                unsafe { std::env::set_var("LATENT0_SS_Q4", "1") };
            }
            let unfused = unfused || q4;
            let store = registry::Store::open(registry::default_dir())?;
            let d = store.resolve(&registry::alias(&model, !unfused, std::env::var_os("LATENT0_SS_I32").is_some()))?;
            let t = Instant::now();
            let v = store.load_verified(&d)?;
            let mut bytes = 0u64;
            for s in &v.m.body.shards {
                bytes += registry::read_store_payload(&store, &v, &s.shard_digest)?.len() as u64;
            }
            println!("OK {d}: signature, plan and {} shards ({:.1} MB) verified in {:.2}s", v.m.body.shards.len(), bytes as f64 / 1e6, t.elapsed().as_secs_f64());
        }
        RegistryCmd::BackfillLite { model, unfused, q4, skip_meta } => {
            if q4 {
                unsafe { std::env::set_var("LATENT0_SS_Q4", "1") };
            }
            let unfused = unfused || q4;
            let store = registry::Store::open(registry::default_dir())?;
            let sk = registry::load_or_create_signing_key(&registry::signing_key_path())?;
            let alias = registry::alias(&model, !unfused, std::env::var_os("LATENT0_SS_I32").is_some());
            let d = store.resolve(&alias)?;
            let t = Instant::now();
            let files = latent0::model::fetch_model_files(&model)?;
            let signed_lite = registry::write_client_lite_bundle(&store, &model, &d, &files, &sk)?;
            if !skip_meta {
                registry::write_verifier_meta_for_existing(&store, &d, &sk)?;
            }
            let static_bytes: u64 = signed_lite.body.files.iter().map(|f| f.bytes).sum();
            let embed_bytes = signed_lite.body.embed_table.as_ref().map(|e| e.bytes).unwrap_or(0);
            println!(
                "Backfilled lightweight artifacts for {} ({d}) in {:.2}s | client-lite static: {:.2} MB | remote embed: {:.1} MB",
                alias,
                t.elapsed().as_secs_f64(),
                static_bytes as f64 / 1e6,
                embed_bytes as f64 / 1e6,
            );
        }
    }
    Ok(())
}

static FUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static FREIVALDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static THRESHOLD: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);
static REASSIGN: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

#[allow(clippy::too_many_arguments)]
fn generate(text: &str, max_new: usize, report: bool, stream_jsonl: bool, workers: usize, threads_per_worker: usize, latency_ms: u64, shares: usize, mac: bool, malicious: &[(usize, String)], verified: bool, remote_workers: Vec<String>, replacement_workers: Vec<String>) -> Result<()> {
    use crate::full::{self, Session};
    anyhow::ensure!(
        shares > 0 || (remote_workers.is_empty() && replacement_workers.is_empty()),
        "remote worker endpoints require --shares"
    );
    println!("Latent0 full-model encrypted inference (CKKS, client-aided)\n");
    let t_all = Instant::now();
    let model_id = crate::model_id();
    let public = if verified {
        let reg_dir = crate::registry::default_dir();
        let _ = crate::registry::sync_registry_index(&reg_dir, &model_id);
        let store = crate::registry::Store::open(reg_dir)?;
        let fused = FUSED.load(std::sync::atomic::Ordering::Relaxed)
            && std::env::var_os("LATENT0_SS_UNFUSED").is_none()
            && std::env::var_os("LATENT0_SS_Q4").is_none();
        let alias = crate::registry::alias(&model_id, fused, std::env::var_os("LATENT0_SS_I32").is_some());
        if let Ok(digest) = store.resolve(&alias) {
            let _ = crate::registry::ensure_manifest_cached(&store, &digest);
            crate::registry::load_or_fetch_client_model(&model_id, &store, &digest)?
        } else {
            latent0::model::load_public_model(&model_id)?
        }
    } else {
        latent0::model::load_public_model(&model_id)?
    };
    let ids = public.tokenize(text)?;
    println!("Prompt tokens: {}", ids.len());
    #[cfg(feature = "ckks")]
    let (seed, _) = load_or_create_seed(&secret_path())?;
    let mut sess = if shares > 0 {
        println!("Starting {shares} isolated secret-sharing parties (MAC integrity: {mac}) — NO CKKS, privacy assumes the {shares} parties do not ALL collude...");
        if remote_workers.is_empty() {
            anyhow::ensure!(replacement_workers.is_empty(), "--replacement-endpoint requires at least one --worker-endpoint");
            Session::start_shares_full(&public, shares, *THRESHOLD.lock().unwrap(), mac, FREIVALDS.load(std::sync::atomic::Ordering::SeqCst), std::time::Duration::from_millis(latency_ms), malicious, threads_per_worker)?
        } else {
            let mut config = latent0_client::SessionConfig::new(shares);
            config.threshold = *THRESHOLD.lock().unwrap();
            config.verify_mac = mac;
            config.verify_freivalds = FREIVALDS.load(std::sync::atomic::Ordering::SeqCst) || verified;
            config.expected_round_latency = std::time::Duration::from_millis(latency_ms);
            config.malicious_parties = malicious.to_vec();
            config.worker_threads = threads_per_worker.max(1);
            config.model_id = Some(crate::model_id());
            config.shards = crate::shard::shards_env();
            config.shard_plan = std::env::var("LATENT0_SHARD_PLAN")
                .ok()
                .map(|plan| crate::shard::parse_plan(&plan))
                .transpose()?;
            config.fused_rounds = FUSED.load(std::sync::atomic::Ordering::SeqCst);
            config.i32_weights = std::env::var_os("LATENT0_SS_I32").is_some();
            config.verified_workers = verified;
            config.full_vector_shares = std::env::var_os("LATENT0_SS_FULL_SHARES").is_some();
            config.lease_timeout = std::time::Duration::from_millis(
                std::env::var("LATENT0_LEASE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000),
            );
            config.max_replacements = std::env::var("LATENT0_MAX_REPLACEMENTS")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(8);
            config.worker_transport = latent0_client::WorkerTransportMode::WebSocket;
            config.worker_endpoints = remote_workers.iter().map(|value| parse_worker_endpoint(value)).collect::<Result<_>>()?;
            config.replacement_endpoints = replacement_workers.iter().map(|value| parse_worker_endpoint(value)).collect::<Result<_>>()?;
            config.moe_routing = crate::ss::moe_routing_from_env();
            Session::start_shares_configured(&public, config)?
        }
    } else {
        #[cfg(feature = "ckks")]
        {
            if workers == 0 {
                println!("Generating rotation keys and starting the isolated server (encodes all 121 public matrices)...");
                Session::start(&public, seed)?
            } else {
                println!("Generating rotation keys and starting a coordinator + {workers} isolated worker processes (column-partitioned products)...");
                Session::start_distributed(&public, seed, workers, threads_per_worker, std::time::Duration::from_millis(latency_ms), 3000)?
            }
        }
        #[cfg(not(feature = "ckks"))]
        {
            let _ = workers;
            anyhow::bail!("this build has no CKKS tier: use --shares N, or build with --features ckks (nightly)")
        }
    };
    let ready = sess.stats.server_ready.clone();
    if sess.stats.shard_ranges.len() > 1 {
        println!("Model split into {} pieces (layer ranges, {} = LM head): {:?}", sess.stats.shard_ranges.len(), public.transformer.cfg.num_hidden_layers, sess.stats.shard_ranges);
        if !sess.stats.shard_rss_bytes.is_empty() {
            println!("CKKS server memory per piece: {:?}", sess.stats.shard_rss_bytes.iter().map(|b| format!("{:.2} GB", *b as f64 / 1e9)).collect::<Vec<_>>());
        }
    }
    println!(
        "Server ready: {} rotation keys ({}), matrices encoded in {:.1}s, server RSS {:.2} GB",
        sess.stats.rotation_keys, human(sess.stats.rotation_key_bytes), ready.encode_s, ready.rss_bytes as f64 / 1e9
    );
    // ---- encrypted prefill
    let t = Instant::now();
    let fused = FUSED.load(std::sync::atomic::Ordering::SeqCst);
    let emb0 = sess.embed(&ids)?;
    let h = if fused { sess.forward_fused(emb0, 0)? } else { sess.forward(emb0, 0)? };
    let mut logits = sess.lm_head(h.last().unwrap())?;
    sess.stats.prefill_wall_s = t.elapsed().as_secs_f64();
    sess.mark_decode_start();
    if let Some(plan) = REASSIGN.lock().unwrap().clone() {
        let r: Vec<(usize, usize)> = plan
            .split(',')
            .map(|x| {
                let (a, b) = x.split_once(':').context("bad --reassign")?;
                Ok((a.trim().parse()?, b.trim().parse()?))
            })
            .collect::<Result<_>>()?;
        let t = Instant::now();
        sess.load_pieces(&r)?;
        println!("Re-assigned model pieces to {r:?} in {:.1}s (workers kept running, links kept open)", t.elapsed().as_secs_f64());
    }
    // ---- plaintext baseline for comparison
    let mut seq = ids.clone();
    let mut comps = Vec::new();
    let mut generated = Vec::new();
    let mut streamed_text = String::new();
    for step in 0..max_new {
        let next = full::argmax(&logits);
        if public.has_local_embeddings() && !public.transformer.layers.is_empty() {
            let base = public.baseline_logits(&seq)?;
            let base_last = base.get(seq.len() - 1)?.to_vec1::<f32>()?;
            let c = full::compare(&public, &base_last, &logits, seq.len() - 1);
            println!(
                "position {:>3}: encrypted top-1 {:?} | plaintext top-1 {:?} | match {} | top-10 overlap {:.0}% | max |Δlogit| {:.2e}",
                c.position, c.encrypted_top1, c.baseline_top1, c.top1_match, c.top10_overlap * 100.0, c.max_abs_logit_err
            );
            comps.push(c);
        } else {
            println!(
                "position {:>3}: encrypted top-1 {:?} (lightweight client; no local FP32 model)",
                seq.len() - 1,
                public.decode(&[next])
            );
        }
        generated.push(next);
        if stream_jsonl {
            let decoded = public.decode(&generated);
            anyhow::ensure!(
                decoded.starts_with(&streamed_text),
                "incremental tokenizer output changed already-streamed text"
            );
            let stable_end = stream_boundary(&decoded);
            if stable_end > streamed_text.len() {
                emit_stream_delta(&decoded[streamed_text.len()..stable_end])?;
                streamed_text = decoded[..stable_end].to_owned();
            }
        }
        seq.push(next);
        if step + 1 < max_new {
            let t = Instant::now();
            let emb = sess.embed(&[next])?;
            let h = if fused { sess.forward_fused(emb, seq.len() - 1)? } else { sess.forward(emb, seq.len() - 1)? };
            logits = sess.lm_head(&h[0])?;
            sess.stats.per_generated_token_wall_s.push(t.elapsed().as_secs_f64());
        }
    }
    let mut stats = sess.finish()?;
    stats.prompt_tokens = ids.len();
    stats.generated_tokens = generated.len();
    stats.wall_s = t_all.elapsed().as_secs_f64();
    if stream_jsonl {
        let decoded = public.decode(&generated);
        let tail = decoded
            .strip_prefix(&streamed_text)
            .context("incremental tokenizer output changed already-streamed text")?;
        if !tail.is_empty() {
            emit_stream_delta(tail)?;
        }
    }
    println!("\nEncrypted continuation: {:?}", public.decode(&generated));
    println!("Full text: {:?}", public.decode(&seq));
    println!("\nServer homomorphic compute: {:.1}s | client crypto: {:.1}s | client plaintext ops: {:.1}s | wall: {:.1}s", stats.server_compute_s, stats.client_crypto_s, stats.client_plain_s, stats.wall_s);
    println!("Prefill ({} tokens): {:.1}s | per generated token: {:?}", ids.len(), stats.prefill_wall_s, stats.per_generated_token_wall_s.iter().map(|x| format!("{x:.1}s")).collect::<Vec<_>>());
    println!("Round trips: {} | upload {} (incl. {} keys) | download {}", stats.round_trips, human(stats.bytes_up), human(stats.rotation_key_bytes), human(stats.bytes_down));
    if let Some(ss) = &stats.secret_sharing {
        println!(
            "Workers: {} parties x {} pieces = {} processes | links encrypted (Noise NK): {} | worker memory {:?}",
            ss.parties,
            ss.shards,
            ss.worker_rss_bytes.len(),
            ss.links_encrypted,
            ss.worker_rss_bytes.iter().map(|b| format!("{:.2} GB", *b as f64 / 1e9)).collect::<Vec<_>>()
        );
        println!(
            "Secret sharing: {} parties{} | integrity check failures {} | rounds recovered without re-run {} | cheaters identified {:?} | late straggler answers ignored {}",
            ss.parties,
            ss.threshold.map(|t| format!(", Shamir t={t}")).unwrap_or_default(),
            ss.mac_failures,
            ss.rounds_recovered,
            ss.cheaters_identified,
            ss.late_responses_ignored
        );
        println!(
            "Wire: download {} on the wire (all replies) | compact rounds {}/{} at {:.1} bits/element | escalations {}",
            human(ss.bytes_down_wire),
            ss.compact_rounds,
            ss.rounds,
            ss.compact_bits_sum as f64 / ss.compact_rounds.max(1) as f64,
            ss.escalations
        );
        if let Some(v) = &ss.verified {
            let dl: u64 = v.ready.iter().map(|r| r.1.fetch.bytes_downloaded).sum();
            let hits: usize = v.ready.iter().map(|r| r.1.fetch.hits).sum();
            let misses: usize = v.ready.iter().map(|r| r.1.fetch.misses).sum();
            println!("Verified (Experiment 6): job {} | model {} | {} workers", v.job_id, v.model_digest, v.workers.len());
            println!(
                "  shards from CDN: {:.1} MB downloaded, cache hits {hits} misses {misses} | load receipts {} | resident (loads, evictions, bytes) {:?}",
                dl as f64 / 1e6,
                v.load_receipts_verified,
                v.resident
            );
            println!(
                "  receipts verified {} rejected {} ({:.3}s) | worker signing {:.3}s | checkpoints {} ({} bytes) | failed attempts {} | stale replies rejected {} | retried rounds {}",
                v.receipts_verified, v.receipts_rejected, v.receipt_verify_s, v.worker_sign_s, v.checkpoints, v.checkpoint_bytes, v.failed_attempts, v.stale_rejected, v.retried_rounds
            );
            for r in &v.replacements {
                println!("  replacement: slot {} piece {} ({}) {} -> {} in {:.2}s, refused candidates {:?}", r.slot, r.piece, r.reason, r.old_worker, r.new_worker, r.secs, r.refused_candidates);
            }
            for r in v.receipt_reject_reasons.iter().take(5) {
                println!("  receipt rejected: {r}");
            }
        }
    }
    if report {
        let j = serde_json::json!({"prompt": text, "stats": stats, "comparisons": comps,
            "generated": public.decode(&generated), "full_text": public.decode(&seq)});
        std::fs::create_dir_all("results")?;
        let name = if shares > 0 { format!("results/ss_full_{}_p{}{}{}_lat{}.json", ids.len(), shares, if mac { "_mac" } else { "" }, if fused { "" } else { "_unfused" }, latency_ms) } else if workers == 0 { format!("results/ckks_full_{}.json", ids.len()) } else { format!("results/ckks_full_{}_w{}.json", ids.len(), workers) };
        let name = std::env::var("LATENT0_REPORT_PATH").unwrap_or(name);
        std::fs::write(&name, serde_json::to_string_pretty(&j)?)?;
        println!("Written: {name}");
    }
    Ok(())
}

fn stream_boundary(decoded: &str) -> usize {
    decoded
        .char_indices()
        .filter(|(_, ch)| {
            ch.is_whitespace()
                || ch.is_ascii_punctuation()
                || matches!(ch, '。' | '，' | '！' | '？' | '；' | '：')
        })
        .map(|(index, ch)| index + ch.len_utf8())
        .last()
        .unwrap_or(0)
}

fn emit_stream_delta(text: &str) -> Result<()> {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &serde_json::json!({"type":"token","text":text}))?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn parse_worker_endpoint(value: &str) -> Result<latent0_client::WorkerEndpoint> {
    let (url, key) = value
        .rsplit_once('=')
        .context("worker endpoint must be URL=64-hex-character-key")?;
    anyhow::ensure!(
        url.starts_with("ws://") || url.starts_with("wss://"),
        "worker endpoint must use ws:// or wss://"
    );
    anyhow::ensure!(
        key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "worker identity key must be 32-byte hex"
    );
    let mut identity_key = [0u8; 32];
    for (index, byte) in identity_key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&key[index * 2..index * 2 + 2], 16)?;
    }
    Ok(latent0_client::WorkerEndpoint {
        url: url.to_owned(),
        identity_key,
    })
}

fn validate_coordinator_url(url: &str) -> Result<()> {
    anyhow::ensure!(
        url.starts_with("http://") || url.starts_with("https://"),
        "coordinator URL must use http:// or https://"
    );
    anyhow::ensure!(
        !url.contains('?') && !url.contains('#'),
        "coordinator URL must be an origin without query or fragment"
    );
    if let Some(rest) = url.strip_prefix("http://") {
        let authority = rest.split('/').next().unwrap_or_default();
        let host = if authority.starts_with('[') {
            authority.split(']').next().unwrap_or_default()
        } else {
            authority.split(':').next().unwrap_or_default()
        };
        anyhow::ensure!(
            matches!(host, "127.0.0.1" | "localhost" | "[::1]"),
            "plain HTTP is allowed only for loopback; use HTTPS for a remote coordinator"
        );
    }
    Ok(())
}

#[cfg(test)]
mod relay_cli_tests {
    use super::*;

    #[test]
    fn parses_coordinator_worker_url_and_pinned_identity() {
        let endpoint = parse_worker_endpoint(&format!("ws://coord/v1/workers/a/session={}", "ab".repeat(32))).unwrap();
        assert_eq!(endpoint.url, "ws://coord/v1/workers/a/session");
        assert_eq!(endpoint.identity_key, [0xab; 32]);
        assert!(parse_worker_endpoint("http://coord/session=ab").is_err());
        assert!(parse_worker_endpoint("ws://coord/session=abcd").is_err());
    }

    #[test]
    fn stream_boundary_holds_an_incomplete_word_until_a_delimiter() {
        assert_eq!(stream_boundary("Hello"), 0);
        assert_eq!(stream_boundary("Hello, world"), 7);
        assert_eq!(stream_boundary("Hello, world!"), 13);
    }
}
