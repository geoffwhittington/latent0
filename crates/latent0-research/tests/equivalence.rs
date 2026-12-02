//! Layer-by-layer and whole-model equivalence of the transformed model, on real weights.
use candle_core::{D, Tensor};
use latent0::key::{PrivateKey, ResidualKind, TransformSpec};
use latent0::model::{self, DEFAULT_MODEL_ID, rms_norm};
use latent0::transform::{Secrets, transform_transformer};
use std::sync::OnceLock;

fn public() -> &'static model::PublicModel {
    static M: OnceLock<model::PublicModel> = OnceLock::new();
    M.get_or_init(|| model::load_public_model(DEFAULT_MODEL_ID).expect("model (run ./setup.sh)"))
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
}

fn specs() -> Vec<TransformSpec> {
    vec![
        TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: true },
        TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: false },
        TransformSpec { residual: ResidualKind::SignedPermutation, inner_gauge: true },
    ]
}

fn hidden_states(p: &model::PublicModel) -> Tensor {
    let ids = p.tokenize("The capital of Finland is").unwrap();
    p.embed_ids(&ids).unwrap()
}

#[test]
fn rmsnorm_is_orthogonally_equivariant_without_gain() {
    let p = public();
    let key = PrivateKey::from_seed_for_research([1; 32], specs()[0]);
    let s = Secrets::derive(&key, &p.transformer);
    let x = hidden_states(p);
    let ones = Tensor::ones(576, candle_core::DType::F32, &candle_core::Device::Cpu).unwrap();
    let lhs = rms_norm(&s.forward_rows(&x).unwrap(), &ones, 1e-5).unwrap();
    let rhs = s.forward_rows(&rms_norm(&x, &ones, 1e-5).unwrap()).unwrap();
    assert!(max_abs(&lhs, &rhs) < 1e-5);
    // ...but the learned gain alone does NOT commute with a rotation (hence folding):
    let g = &p.transformer.layers[0].attn_norm;
    let lhs = rms_norm(&s.forward_rows(&x).unwrap(), g, 1e-5).unwrap();
    let rhs = s.forward_rows(&rms_norm(&x, g, 1e-5).unwrap()).unwrap();
    assert!(max_abs(&lhs, &rhs) > 1e-2);
}

#[test]
fn individual_blocks_are_equivalent() {
    let p = public();
    let x = hidden_states(p);
    let seq = x.dim(0).unwrap();
    for (i, spec) in specs().into_iter().enumerate() {
        let key = PrivateKey::from_seed_for_research([10 + i as u8; 32], spec);
        let s = Secrets::derive(&key, &p.transformer);
        let t = transform_transformer(&p.transformer, &s).unwrap();
        let (c, ct) = (p.transformer.ctx(seq).unwrap(), t.ctx(seq).unwrap());
        for li in [0usize, 7, 29] {
            let (l, lt) = (&p.transformer.layers[li], &t.layers[li]);
            let eps = 1e-5;
            // attention sub-block: output must equal Q · original output
            let a = p.transformer.attention(l, &rms_norm(&x, &l.attn_norm, eps).unwrap(), &c).unwrap();
            let xt = s.forward_rows(&x).unwrap();
            let at = t.attention(lt, &rms_norm(&xt, &lt.attn_norm, eps).unwrap(), &ct).unwrap();
            let e = max_abs(&s.inverse_rows(&at).unwrap(), &a) / max_abs(&a, &a.zeros_like().unwrap());
            assert!(e < 1e-5, "{} layer {li} attention err {e}", spec.id());
            // MLP sub-block
            let m = p.transformer.mlp(l, &rms_norm(&x, &l.mlp_norm, eps).unwrap()).unwrap();
            let mt = t.mlp(lt, &rms_norm(&xt, &lt.mlp_norm, eps).unwrap()).unwrap();
            let e = max_abs(&s.inverse_rows(&mt).unwrap(), &m) / max_abs(&m, &m.zeros_like().unwrap());
            assert!(e < 1e-5, "{} layer {li} mlp err {e}", spec.id());
        }
    }
}

#[test]
fn full_model_logits_match_baseline() {
    let p = public();
    for text in ["The capital of Finland is", "Explain why the sky appears blue.", "A customer has a balance of 85000 euros."] {
        let ids = p.tokenize(text).unwrap();
        let base = p.baseline_logits(&ids).unwrap();
        for (i, spec) in specs().into_iter().enumerate() {
            let key = PrivateKey::from_seed_for_research([20 + i as u8; 32], spec);
            let s = Secrets::derive(&key, &p.transformer);
            let t = transform_transformer(&p.transformer, &s).unwrap();
            let h = t.forward_hidden(&s.forward_rows(&p.embed_ids(&ids).unwrap()).unwrap()).unwrap();
            let rec = p.logits_from_hidden(&s.inverse_rows(&h).unwrap()).unwrap();
            let e = max_abs(&rec, &base);
            assert!(e < 1e-3, "{text:?} {} max logit err {e}", spec.id());
            let a = base.argmax(D::Minus1).unwrap().to_vec1::<u32>().unwrap();
            let b = rec.argmax(D::Minus1).unwrap().to_vec1::<u32>().unwrap();
            assert_eq!(a, b, "top-1 disagreement");
        }
    }
}

#[test]
fn original_weights_untouched_in_memory() {
    let p = public();
    let before = p.transformer.layers[3].q.sum_all().unwrap().to_scalar::<f32>().unwrap();
    let key = PrivateKey::from_seed_for_research([5; 32], specs()[0]);
    let s = Secrets::derive(&key, &p.transformer);
    let _t = transform_transformer(&p.transformer, &s).unwrap();
    let after = p.transformer.layers[3].q.sum_all().unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(before, after);
}

/// The incremental KV-cached forward (client-side draft model) matches the full forward,
/// including after truncating rejected positions.
#[test]
fn cached_forward_matches_full_forward_with_truncation() {
    let m = latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap();
    let ids = m.tokenize("The capital of Finland is Helsinki, and the capital of Sweden is").unwrap();
    let full = m.baseline_logits(&ids).unwrap().to_vec2::<f32>().unwrap();
    let mut c = m.new_cache();
    let a = m.logits_cached(&ids[..5], &mut c).unwrap().to_vec2::<f32>().unwrap();
    // speculative step: append 3 junk tokens, then roll back and continue with the real ones
    let _ = m.logits_cached(&[1, 2, 3], &mut c).unwrap();
    c.truncate(5).unwrap();
    let mut rows = a;
    for &t in &ids[5..] {
        rows.extend(m.logits_cached(&[t], &mut c).unwrap().to_vec2::<f32>().unwrap());
    }
    assert_eq!(c.len(), ids.len());
    let mut max = 0f32;
    for (r, f) in rows.iter().zip(&full) {
        for (x, y) in r.iter().zip(f) {
            max = max.max((x - y).abs());
        }
    }
    assert!(max < 2e-3, "max |logit diff| {max}");
}
