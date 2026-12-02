//! Reusable CKKS engine: client (secret key) and server (public keys only) for
//! products of encrypted vectors by public matrices, several tokens per ciphertext.
//!
//! Slot layout: one token per ciphertext group. A vector of `len` entries is split
//! into ciphertexts of `chunk <= PERIOD` entries, each replicated every PERIOD slots
//! (log_sparsity = log2(SLOTS / PERIOD)). Replication bounds the number of plaintext
//! diagonals by PERIOD, which keeps encoding cost and memory down.
//! (Packing DIFFERENT tokens into the replicas is not supported by the library's
//! periodic maps: it was tried and gives wrong results.)

use anyhow::{Result, ensure};
use poulpy_blas::{
    api::{BlasEncodingOps, BlasMatVecOperandPreparedFactory, BlasMatVecOps},
    layouts::{
        BlasMatVecOperandAlloc, BlasMatVecOperandLayout, BlasMatVecOperandPrepared, BlasVector, BlasVectorAlloc,
        BlasVectorLayout, BlasVectorOwned, BlasVectorShape, matvec_pt_galois_elements,
    },
};
use poulpy_ckks::prelude::*;
use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Base2K, Degree, GGLWELayout, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWESecretAlloc,
        GLWETensorKeyLayout, GetAutomorphismKey, GetTensorKey, LWEInfos, Rank, TorusPrecision,
        prepared::{GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef, GLWESecretPrepared, GLWETensorKeyPreparedBackendRef},
    },
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, CyclotomicOrder, Module, ReaderFrom, ScratchOwned, WriterTo},
    source::Source,
};
use std::collections::{BTreeSet, HashMap};

#[cfg(target_arch = "x86_64")]
pub type BE = poulpy_cpu_avx::NTT4x30AvxRayon;
#[cfg(not(target_arch = "x86_64"))]
pub type BE = poulpy_cpu_portable::NTT4x30Portable;

pub const N: usize = 8192;
pub const SLOTS: usize = N / 2;
pub const BASE2K: usize = 52;
pub const K: usize = 104;
pub const LOG_DELTA: usize = 40;
pub const LOG_P: usize = 30;
pub const PERIOD: usize = 1024;
pub const SECRET_NONZERO_PROB: f64 = 2.0 / 3.0;

pub type Atk = GLWEAutomorphismKeyPrepared<<BE as Backend>::OwnedBuf, BE>;
pub type Ct = poulpy_ckks::layouts::CKKSCiphertextOwned<BE>;
pub type Vector = BlasVectorOwned<BE>;

pub fn ct_layout(k: usize) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout { n: Degree(N as u32), base2k: Base2K(BASE2K as u32), k: TorusPrecision(k as u32), rank: Rank(1) },
        meta: GLWEPlaintextMeta { scale: Scale::Log(LOG_DELTA), slots: SlotsKind::Complex, log_sparsity: 0 },
    }
}

pub fn atk_layout() -> GLWEAutomorphismKeyLayout {
    GLWEAutomorphismKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        dnum: GGLWELayout::dnum_for_input(K.into(), BASE2K.into()),
        k_aux: (BASE2K + N.ilog2() as usize).into(),
        rank: Rank(1),
        k_digit: BASE2K.into(),
    }
}

fn tsk_layout() -> GLWETensorKeyLayout {
    GLWETensorKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        dnum: GGLWELayout::dnum_for_input(K.into(), BASE2K.into()),
        k_aux: (BASE2K + N.ilog2() as usize).into(),
        rank: Rank(1),
        k_digit: BASE2K.into(),
    }
}

/// Vector of `len` entries split into ciphertexts of at most `chunk` entries.
pub fn vshape(len: usize, chunk: usize) -> BlasVectorShape {
    BlasVectorShape::new(len, chunk, 0, 1)
}

/// Chunk size used for a vector of `len` entries.
pub fn chunk_for(len: usize) -> usize {
    let n = len.div_ceil(PERIOD);
    len.div_ceil(n)
}

/// Replication period of an input vector of `len` entries: the next power of two
/// above its chunk. The product's plaintext diagonals are bounded by this period,
/// so a narrow column partition costs proportionally less.
pub fn in_period(len: usize) -> usize {
    chunk_for(len).next_power_of_two().min(PERIOD)
}

pub fn operand_layout(rows: usize, cols: usize, log_budget: usize) -> BlasMatVecOperandLayout {
    BlasMatVecOperandLayout::new(
        SLOTS,
        vshape(cols, chunk_for(cols)),
        in_period(cols),
        vshape(rows, chunk_for(rows)),
        PERIOD,
        BASE2K.into(),
        CoeffsMeta::from_delta_budget(LOG_P, log_budget),
    )
    .with_optimal_bsgs()
}

pub fn galois_elements(layouts: &[BlasMatVecOperandLayout]) -> Vec<i64> {
    let m = Module::<BE>::new(N as u64);
    let mut s = BTreeSet::new();
    for l in layouts {
        s.extend(matvec_pt_galois_elements(m.cyclotomic_order(), l));
    }
    s.into_iter().collect()
}

pub struct Keys {
    pub atks: HashMap<i64, Atk>,
}
impl GetAutomorphismKey<BE> for Keys {
    fn lookup_automorphism_key(&self, p: i64, k: TorusPrecision) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.atks.lookup_automorphism_key(p, k)
    }
}
impl GetTensorKey<BE> for Keys {
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        unreachable!("products by public matrices never relinearize")
    }
}

fn fresh_source() -> Source {
    let mut s = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut s);
    Source::new(s)
}

// ------------------------------------------------------------------ serialization helpers

pub fn ct_to_bytes(ct: &Ct) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    ct.write_to(&mut b)?;
    Ok(b)
}

/// Metadata travels separately from the GLWE bytes.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct CtMeta {
    pub k: usize,
    pub log_delta: usize,
    pub log_sparsity: usize,
    pub real: bool,
}

pub fn ct_meta(ct: &Ct) -> CtMeta {
    let m = ct.meta();
    CtMeta { k: ct.k().as_usize(), log_delta: ct.log_delta(), log_sparsity: m.log_sparsity, real: matches!(m.slots, SlotsKind::Real) }
}

pub fn ct_from_bytes(module: &Module<BE>, meta: CtMeta, b: &[u8]) -> Result<Ct> {
    ensure!(meta.k <= K && meta.log_delta <= meta.k, "bad ciphertext metadata");
    let mut ct = module.ckks_ciphertext_alloc(BASE2K.into(), meta.k.into());
    ct.read_from(&mut &b[..])?;
    ct.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(meta.log_delta),
        slots: if meta.real { SlotsKind::Real } else { SlotsKind::Complex },
        log_sparsity: meta.log_sparsity,
    });
    Ok(ct)
}

// ------------------------------------------------------------------ client

pub struct Client {
    pub module: Module<BE>,
    sk_raw: poulpy_core::layouts::BackendGLWESecret<BE>,
    sk: GLWESecretPrepared<<BE as Backend>::OwnedBuf, BE>,
    scratch: ScratchOwned<BE>,
}

impl Client {
    pub fn new(seed: [u8; 32]) -> Self {
        let module = Module::<BE>::new(N as u64);
        let mut xs = Source::new(seed);
        let mut sk_raw = module.glwe_secret_alloc_from_infos(&ct_layout(K));
        module.glwe_secret_fill_ternary_prob(&mut sk_raw, SECRET_NONZERO_PROB, &mut xs);
        let mut sk = module.glwe_secret_prepared_alloc_from_infos(&ct_layout(K));
        module.glwe_secret_prepare(&mut sk, &sk_raw);
        let scratch =
            ScratchOwned::<BE>::alloc(module.ckks_all_ops_with_atk_tmp_bytes(&ct_layout(K), &ct_layout(K), &tsk_layout(), &atk_layout()));
        Self { module, sk_raw, sk, scratch }
    }

    /// Public rotation keys (serialized, unprepared) for the given Galois elements.
    pub fn rotation_keys(&mut self, elements: &[i64]) -> Result<Vec<(i64, Vec<u8>)>> {
        let (mut xa, mut xe) = (fresh_source(), fresh_source());
        let m = &self.module;
        let mut out = Vec::new();
        for &p in elements {
            let mut atk = m.glwe_automorphism_key_alloc_from_infos(&atk_layout());
            m.glwe_automorphism_key_encrypt_sk(&mut atk, p, &self.sk_raw, &mut xe, &mut xa, &mut self.scratch.borrow());
            let mut b = Vec::new();
            atk.write_to(&mut b)?;
            out.push((p, b));
        }
        Ok(out)
    }

    /// Encrypt one token vector (replicated every `in_period(len)` slots), fresh randomness per call.
    pub fn encrypt(&mut self, v: &[f64]) -> Result<Vec<Ct>> {
        let len = v.len();
        let chunk = chunk_for(len);
        let period = in_period(len);
        let nct = len.div_ceil(chunk);
        let (mut xa, mut xe) = (fresh_source(), fresh_source());
        let im = vec![0.0f64; SLOTS];
        let mut cts = Vec::with_capacity(nct);
        for t in 0..nct {
            let mut re = vec![0.0f64; SLOTS];
            for e in 0..chunk {
                if let Some(x) = v.get(t * chunk + e) {
                    for q in 0..SLOTS / period {
                        re[q * period + e] = *x;
                    }
                }
            }
            let m = &self.module;
            let mut pt = m.ckks_plaintext_alloc_from_slots(m.ckks_max_slots(), BASE2K.into(), K.into());
            pt.set_meta(ct_layout(K).meta);
            m.ckks_encode_slots_host_into(&mut pt, &re, &im, &mut self.scratch.borrow())?;
            let mut ct = m.ckks_ciphertext_alloc(BASE2K.into(), K.into());
            m.ckks_encrypt_sk(&mut ct, &pt, &self.sk, &mut xe, &mut xa, &mut self.scratch.borrow())?;
            ct.set_log_sparsity((SLOTS / period).ilog2() as usize);
            cts.push(ct);
        }
        Ok(cts)
    }

    /// Decrypt a vector of length `len`.
    pub fn decrypt(&mut self, cts: &[Ct], len: usize) -> Result<Vec<f64>> {
        let chunk = chunk_for(len);
        let mut out = vec![0.0f64; len];
        for (t, ct) in cts.iter().enumerate() {
            let m = &self.module;
            let mut pt = m.ckks_plaintext_alloc_from_infos(ct);
            m.ckks_decrypt(&mut pt, ct, &self.sk, &mut self.scratch.borrow())?;
            let (mut re, mut im) = (vec![0.0f64; SLOTS], vec![0.0f64; SLOTS]);
            m.ckks_decode_slots_host_into(&pt, &mut re, &mut im, &mut self.scratch.borrow())?;
            for e in 0..chunk {
                if t * chunk + e < len {
                    out[t * chunk + e] = re[e];
                }
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ server
pub struct Linear {
    pub rows: usize,
    pub cols: usize,
    pub layout: BlasMatVecOperandLayout,
    pub op: BlasMatVecOperandPrepared<BE>,
}

pub struct Server {
    pub module: Module<BE>,
    pub keys: Keys,
}

impl Server {
    /// The server only ever sees serialized PUBLIC rotation keys.
    pub fn new(keys: &[(i64, Vec<u8>)]) -> Result<Self> {
        let module = Module::<BE>::new(N as u64);
        let mut scratch = ScratchOwned::<BE>::alloc(module.glwe_automorphism_key_prepare_tmp_bytes(&atk_layout()));
        let mut atks = HashMap::new();
        for (p, b) in keys {
            let mut atk = module.glwe_automorphism_key_alloc_from_infos(&atk_layout());
            atk.read_from(&mut &b[..])?;
            let mut prep = module.glwe_automorphism_key_prepared_alloc_from_infos(&atk_layout());
            module.glwe_automorphism_key_prepare(&mut prep, &atk, &mut scratch.borrow());
            atks.insert(*p, prep);
        }
        Ok(Self { module, keys: Keys { atks } })
    }

    /// Add (more) public rotation keys.
    pub fn add_keys(&mut self, keys: &[(i64, Vec<u8>)]) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let module = &self.module;
        let mut scratch = ScratchOwned::<BE>::alloc(module.glwe_automorphism_key_prepare_tmp_bytes(&atk_layout()));
        for (p, b) in keys {
            let mut atk = module.glwe_automorphism_key_alloc_from_infos(&atk_layout());
            atk.read_from(&mut &b[..])?;
            let mut prep = module.glwe_automorphism_key_prepared_alloc_from_infos(&atk_layout());
            module.glwe_automorphism_key_prepare(&mut prep, &atk, &mut scratch.borrow());
            self.keys.atks.insert(*p, prep);
        }
        Ok(())
    }

    /// Encode a public matrix `w` (`rows x cols`, row-major).
    pub fn linear(&self, w: &[f32], rows: usize, cols: usize) -> Result<Linear> {
        let maxabs = w.iter().fold(0f32, |a, b| a.max(b.abs())) as f64;
        let log_budget = (maxabs.max(1.0).log2().ceil() as usize) + 2;
        self.linear_with_budget(w, rows, cols, log_budget)
    }

    /// Encode with an explicit magnitude budget (so column slices of one matrix share metadata).
    pub fn linear_with_budget(&self, w: &[f32], rows: usize, cols: usize, log_budget: usize) -> Result<Linear> {
        ensure!(w.len() == rows * cols, "matrix size");
        let layout = operand_layout(rows, cols, log_budget);
        let m = &self.module;
        let mut op = m.blas_matvec_operand_alloc_from_infos(&layout);
        let mut s = ScratchOwned::<BE>::alloc(BlasEncodingOps::<_, f64>::blas_matvec_operand_encode_tmp_bytes(m, &op));
        BlasEncodingOps::<_, f64>::blas_matvec_operand_encode(
            m,
            &mut op,
            |r, c| w[r * cols + c] as f64,
            &mut s.borrow(),
        )?;
        let mut prep = m.blas_matvec_operand_prepared_alloc_from_infos(&layout);
        let mut s2 = ScratchOwned::<BE>::alloc(m.blas_matvec_operand_prepare_tmp_bytes(&layout));
        m.blas_matvec_operand_prepare(&mut prep, &op, &mut s2.borrow());
        Ok(Linear { rows, cols, layout, op: prep })
    }

    pub fn apply(&self, l: &Linear, input: Vec<Ct>) -> Result<Vec<Ct>> {
        let a = BlasVector::from_cts(input, vshape(l.cols, chunk_for(l.cols))).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let out_layout = CKKSLayout {
            glwe_layout: GLWELayout { k: TorusPrecision((K - LOG_P) as u32), ..ct_layout(K).glwe_layout },
            meta: GLWEPlaintextMeta::default(),
        };
        let m = &self.module;
        let mut res = m.blas_vector_alloc_from_infos(&BlasVectorLayout::new(out_layout, vshape(l.rows, chunk_for(l.rows))));
        let mut s = ScratchOwned::<BE>::alloc(m.blas_matvec_pt_tmp_bytes(&res, &l.op, &a, &atk_layout()));
        m.blas_matvec_pt(&mut res, &l.op, &a, &self.keys, &mut s.borrow())?;
        let mut cts = res.into_cts();
        let mut ns = ScratchOwned::<BE>::alloc(poulpy_core::api::GLWENormalize::glwe_normalize_tmp_bytes(m));
        for ct in cts.iter_mut() {
            poulpy_core::api::GLWENormalize::glwe_normalize_assign(m, ct, &mut ns.borrow());
        }
        Ok(cts)
    }
}

pub fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        .map(|p| p * 4096)
        .unwrap_or(0)
}

pub fn add_tmp_bytes(module: &Module<BE>) -> usize {
    module.ckks_all_ops_with_atk_tmp_bytes(&ct_layout(K), &ct_layout(K), &tsk_layout(), &atk_layout())
}

/// `a += b` homomorphically (no key needed).
pub fn add_assign(module: &Module<BE>, a: &mut Ct, b: &Ct, scratch: &mut ScratchOwned<BE>) -> Result<()> {
    module.ckks_add_assign(a, b, &mut scratch.borrow())?;
    poulpy_core::api::GLWENormalize::glwe_normalize_assign(module, a, &mut scratch.borrow());
    Ok(())
}
