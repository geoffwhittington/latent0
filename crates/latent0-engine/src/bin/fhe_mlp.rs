//! Fully homomorphic MLP block (no client round): quantifies the "fully FHE" blocker.
//!
//!   n  (client-encrypted, RMS-normalised hidden state, 576)
//!   g = W_gate·diag(γ) n,  u = W_up·diag(γ) n          plaintext-matrix x ciphertext (rotations)
//!   s = SiLU(g)  via Chebyshev polynomial of SiLU(8y) on y = g/8 ∈ [-1,1]   (ct×ct, relinearisation)
//!   m = s ⊙ u                                          ct×ct product
//!   y = W_down m                                       plaintext-matrix x ciphertext
//!
//! N = 16384 (8192 slots), log Q = 364 (+66 key bits = 430 <= 438: HE-standard 128-bit bound for N=2^14).
use anyhow::Result;
use poulpy_blas::{
    api::{BlasEncodingOps, BlasMatVecOperandPreparedFactory, BlasMatVecOps},
    layouts::{BlasMatVecOperandAlloc, BlasMatVecOperandLayout, BlasVector, BlasVectorAlloc, BlasVectorLayout, BlasVectorShape, matvec_pt_galois_elements},
};
use poulpy_ckks::prelude::*;
use poulpy_ckks::{
    api::CKKSPolynomialEvaluationOps,
    polynomial::{Basis, CKKSPolynomialEncode, Polynomial},
    power_basis::{CKKSPowerBasisGen, PowerBasis},
};
use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWETensorKeyEncryptSk,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling, GLWETensorKeyPreparedFactory},
    layouts::{
        Base2K, Degree, GGLWELayout, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWESecretAlloc, GLWETensorKeyAlloc,
        GLWETensorKeyLayout, GetAutomorphismKey, GetTensorKey, LWEInfos, Rank, TorusPrecision,
        prepared::{GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef, GLWETensorKeyPrepared, GLWETensorKeyPreparedBackendRef},
    },
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, CyclotomicOrder, HostBytesBackend, Module, ScratchOwned},
    source::Source,
};
use std::collections::HashMap;
use std::time::Instant;

type BE = latent0_engine::engine::BE;
const N: usize = 16384;
const SLOTS: usize = N / 2;
const BASE2K: usize = 52;
const K: usize = 364;
const LOG_DELTA: usize = 40;
const LOG_P: usize = 30;
const PERIOD: usize = 1024;
const DEG: usize = 31;
const B_LOG: i64 = 3; // SiLU interval [-8, 8]

fn ct_layout(k: usize) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout { n: Degree(N as u32), base2k: Base2K(BASE2K as u32), k: TorusPrecision(k as u32), rank: Rank(1) },
        meta: GLWEPlaintextMeta { scale: Scale::Log(LOG_DELTA), slots: SlotsKind::Complex, log_sparsity: 0 },
    }
}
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
fn chunk_for(len: usize) -> usize {
    let n = len.div_ceil(PERIOD);
    len.div_ceil(n)
}
fn vshape(len: usize) -> BlasVectorShape {
    BlasVectorShape::new(len, chunk_for(len), 0, 1)
}
fn layout(rows: usize, cols: usize, budget: usize) -> BlasMatVecOperandLayout {
    BlasMatVecOperandLayout::new(SLOTS, vshape(cols), PERIOD, vshape(rows), PERIOD, BASE2K.into(), CoeffsMeta::from_delta_budget(LOG_P, budget)).with_optimal_bsgs()
}

struct Keys {
    atks: HashMap<i64, GLWEAutomorphismKeyPrepared<<BE as Backend>::OwnedBuf, BE>>,
    tsk: GLWETensorKeyPrepared<<BE as Backend>::OwnedBuf, BE>,
}
impl GetAutomorphismKey<BE> for Keys {
    fn lookup_automorphism_key(&self, p: i64, k: TorusPrecision) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.atks.lookup_automorphism_key(p, k)
    }
}
impl GetTensorKey<BE> for Keys {
    fn lookup_tensor_key(&self, k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        self.tsk.lookup_tensor_key(k)
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn main() -> Result<()> {
    let public = latent0::model::load_public_model(&latent0_engine::model_id())?;
    let l = &public.transformer.layers[0];
    let fold = |w: &candle_core::Tensor| -> Result<Vec<f32>> { Ok(w.broadcast_mul(&l.mlp_norm.unsqueeze(0)?)?.flatten_all()?.to_vec1::<f32>()?) };
    let (wg, wu, wd) = (fold(&l.gate)?, fold(&l.up)?, l.down.flatten_all()?.to_vec1::<f32>()?);
    let (d, inter) = (576usize, 1536usize);
    // client input: normalised hidden state of the last token after layer-0 attention
    let ids = public.tokenize("The capital of Finland is")?;
    let x = public.embed_ids(&ids)?;
    let c = public.transformer.ctx(ids.len())?;
    let h = (&x + public.transformer.attention(l, &latent0::model::rms_norm(&x, &l.attn_norm, 1e-5)?, &c)?)?;
    let ones = candle_core::Tensor::ones(d, candle_core::DType::F32, &candle_core::Device::Cpu)?;
    let n = latent0::model::rms_norm(&h, &ones, 1e-5)?.get(ids.len() - 1)?.to_vec1::<f32>()?;
    let n: Vec<f64> = n.iter().map(|v| *v as f64).collect();
    let mv = |w: &[f32], r: usize, cc: usize, v: &[f64]| -> Vec<f64> { (0..r).map(|i| (0..cc).map(|k| w[i * cc + k] as f64 * v[k]).sum()).collect() };
    let g = mv(&wg, inter, d, &n);
    let u = mv(&wu, inter, d, &n);
    let m: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
    let want = mv(&wd, d, inter, &m);

    // ---- client: keys
    let t = Instant::now();
    let module = Module::<BE>::new(N as u64);
    let host = Module::<HostBytesBackend>::new(N as u64);
    let mut xs = Source::new([11u8; 32]);
    let mut xa = Source::new([12u8; 32]);
    let mut xe = Source::new([13u8; 32]);
    let mut sk_raw = module.glwe_secret_alloc_from_infos(&ct_layout(K));
    module.glwe_secret_fill_ternary_prob(&mut sk_raw, 2.0 / 3.0, &mut xs);
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(&ct_layout(K));
    module.glwe_secret_prepare(&mut sk, &sk_raw);
    let mut scratch = ScratchOwned::<BE>::alloc(module.ckks_all_ops_with_atk_tmp_bytes(&ct_layout(K), &ct_layout(K), &tsk_layout(), &atk_layout()));
    let budget = |w: &[f32]| (w.iter().fold(0f32, |a, b| a.max(b.abs())) as f64).max(1.0).log2().ceil() as usize + 2;
    let lg = layout(inter, d, budget(&wg));
    let lu = layout(inter, d, budget(&wu));
    let ld = layout(d, inter, budget(&wd));
    let mut el: Vec<i64> = Vec::new();
    for lay in [&lg, &lu, &ld] {
        el.extend(matvec_pt_galois_elements(module.cyclotomic_order(), lay));
    }
    el.sort();
    el.dedup();
    let mut atks = HashMap::new();
    for &p in &el {
        let mut a = module.glwe_automorphism_key_alloc_from_infos(&atk_layout());
        module.glwe_automorphism_key_encrypt_sk(&mut a, p, &sk_raw, &mut xe, &mut xa, &mut scratch.borrow());
        let mut pr = module.glwe_automorphism_key_prepared_alloc_from_infos(&atk_layout());
        module.glwe_automorphism_key_prepare(&mut pr, &a, &mut scratch.borrow());
        atks.insert(p, pr);
    }
    let mut tsk_raw = module.glwe_tensor_key_alloc_from_infos(&tsk_layout());
    module.glwe_tensor_key_encrypt_sk(&mut tsk_raw, &sk_raw, &mut xe, &mut xa, &mut scratch.borrow());
    let mut tsk = module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout());
    module.glwe_tensor_key_prepare(&mut tsk, &tsk_raw, &mut scratch.borrow());
    let keys = Keys { atks, tsk };
    println!("N={N}, log Q={K}: keygen {:.1}s ({} rotation keys + relinearisation key)", t.elapsed().as_secs_f64(), el.len());

    // ---- client: encrypt n (replicated every PERIOD slots)
    let mut re = vec![0f64; SLOTS];
    for q in 0..SLOTS / PERIOD {
        re[q * PERIOD..q * PERIOD + d].copy_from_slice(&n);
    }
    let mut pt = module.ckks_plaintext_alloc_from_slots(module.ckks_max_slots(), BASE2K.into(), K.into());
    pt.set_meta(ct_layout(K).meta);
    module.ckks_encode_slots_host_into(&mut pt, &re, &vec![0f64; SLOTS], &mut scratch.borrow())?;
    let mut ct = module.ckks_ciphertext_alloc(BASE2K.into(), K.into());
    module.ckks_encrypt_sk(&mut ct, &pt, &sk, &mut xe, &mut xa, &mut scratch.borrow())?;
    ct.set_log_sparsity((SLOTS / PERIOD).ilog2() as usize);

    // ---- server (public keys only): the whole MLP block
    let encode = |w: &[f32], lay: &BlasMatVecOperandLayout, cc: usize| -> Result<_> {
        let mut op = module.blas_matvec_operand_alloc_from_infos(lay);
        let mut s = ScratchOwned::<BE>::alloc(BlasEncodingOps::<_, f64>::blas_matvec_operand_encode_tmp_bytes(&module, &op));
        BlasEncodingOps::<_, f64>::blas_matvec_operand_encode(&module, &mut op, |r, c| w[r * cc + c] as f64, &mut s.borrow())?;
        let mut prep = module.blas_matvec_operand_prepared_alloc_from_infos(lay);
        let mut s2 = ScratchOwned::<BE>::alloc(module.blas_matvec_operand_prepare_tmp_bytes(lay));
        module.blas_matvec_operand_prepare(&mut prep, &op, &mut s2.borrow());
        Ok(prep)
    };
    let te = Instant::now();
    let (og, ou, od) = (encode(&wg, &lg, d)?, encode(&wu, &lu, d)?, encode(&wd, &ld, inter)?);
    println!("encode 3 public matrices: {:.1}s", te.elapsed().as_secs_f64());
    let apply = |op, lay: &BlasMatVecOperandLayout, rows: usize, cols: usize, input: Vec<_>, k_in: usize| -> Result<Vec<_>> {
        let a = BlasVector::from_cts(input, vshape(cols)).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let ol = CKKSLayout { glwe_layout: GLWELayout { k: TorusPrecision((k_in - LOG_P) as u32), ..ct_layout(K).glwe_layout }, meta: GLWEPlaintextMeta::default() };
        let mut res = module.blas_vector_alloc_from_infos(&BlasVectorLayout::new(ol, vshape(rows)));
        let mut s = ScratchOwned::<BE>::alloc(module.blas_matvec_pt_tmp_bytes(&res, op, &a, &atk_layout()));
        module.blas_matvec_pt(&mut res, op, &a, &keys, &mut s.borrow())?;
        let _ = lay;
        Ok(res.into_cts())
    };
    let ts = Instant::now();
    let t0 = Instant::now();
    let gct = apply(&og, &lg, inter, d, vec![ct.clone()], K)?;
    let uct = apply(&ou, &lu, inter, d, vec![ct], K)?;
    let t_proj = t0.elapsed().as_secs_f64();
    println!("gate/up: {} + {} ciphertexts, k={} log_delta={}  ({:.2}s)", gct.len(), uct.len(), gct[0].k().as_usize(), gct[0].log_delta(), t_proj);
    // SiLU polynomial
    let poly = Polynomial::chebyshev_interpolate(DEG, -1.0f64, 1.0f64, |y| silu(y * (1u64 << B_LOG) as f64))?;
    let bsgs = poly.encode_bsgs(&host, BASE2K.into(), CoeffsMeta::from_delta_budget(LOG_DELTA, 5))?;
    let t1 = Instant::now();
    let mut mcts = Vec::new();
    for (mut gc, uc) in gct.into_iter().zip(uct) {
        module.ckks_div_pow2_assign(B_LOG as usize, &mut gc)?; // exact y = g / 8
        let scaled = gc;
        let mut pb = PowerBasis::new(Basis::Chebyshev, scaled);
        pb.populate(DEG, bsgs.log_split(), bsgs.parity(), &module, &keys.tsk, &mut scratch.borrow())?;
        let mut sct = module.ckks_ciphertext_alloc(BASE2K.into(), K.into());
        module.ckks_eval_poly_real_const_coeffs_from_power_basis::<_, _, poulpy_ckks::layouts::CKKSCiphertextOwned<BE>, _, _>(&mut sct, &pb, &bsgs, &keys.tsk, &mut scratch.borrow())?;
        println!("  SiLU(g): k={} log_delta={}", sct.k().as_usize(), sct.log_delta());
        module.ckks_mul_assign(&mut sct, &uc, &keys.tsk, &mut scratch.borrow())?;
        println!("  SiLU(g)*u: k={} log_delta={}", sct.k().as_usize(), sct.log_delta());
        mcts.push(sct);
    }
    let t_silu = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let k_in = mcts[0].k().as_usize();
    let yct = apply(&od, &ld, d, inter, mcts, k_in)?;
    let t_down = t2.elapsed().as_secs_f64();
    let server_s = ts.elapsed().as_secs_f64();
    // ---- client: decrypt
    let mut pto = module.ckks_plaintext_alloc_from_infos(&yct[0]);
    module.ckks_decrypt(&mut pto, &yct[0], &sk, &mut scratch.borrow())?;
    let (mut yr, mut yi) = (vec![0f64; SLOTS], vec![0f64; SLOTS]);
    module.ckks_decode_slots_host_into(&pto, &mut yr, &mut yi, &mut scratch.borrow())?;
    let err = yr[..d].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let mx = want.iter().fold(0f64, |a, b| a.max(b.abs()));
    let poly_err = (0..2001).map(|i| { let y = -1.0 + i as f64 / 1000.0; (poly.evaluate_on_interval(y) - silu(8.0 * y)).abs() }).fold(0.0, f64::max);
    println!(
        "\nFULLY ENCRYPTED MLP block (one token): server {:.2}s = gate/up {:.2}s + SiLU&⊙ {:.2}s + down {:.2}s; final k={} \nmax |y - plaintext| = {:.3e} (max |y| = {:.2}); SiLU polynomial degree {DEG} error on [-8,8] = {:.1e}",
        server_s, t_proj, t_silu, t_down, yct[0].k().as_usize(), err, mx, poly_err
    );
    Ok(())
}
