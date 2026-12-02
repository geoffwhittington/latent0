//! Mixture of experts, option B ("compute every expert"), on the secret-sharing tier with a real
//! MoE: IBM Granite-3.1 1B-A400M (32 experts, top-8, 24 layers).
//!
//! The workers hold the dense view (all experts' gate/up stacked, all down projections side by
//! side) and compute every expert on shares. The client evaluates the router on its own
//! plaintext residual, takes the top-k softmax and scales each expert's activations: unselected
//! experts' down-projection inputs are shares of zero, so no worker learns which experts were
//! chosen. Every outsourced map is Freivalds-checked.

use latent0_engine::full::Session;
use std::sync::OnceLock;

const GRANITE: &str = "ibm-granite/granite-3.1-1b-a400m-instruct";

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe {
        std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks"));
        std::env::set_var("LATENT0_MODEL", GRANITE);
        // fused rounds would add ~2× the expert weights as product matrices: MoE runs unfused
        std::env::set_var("LATENT0_SS_UNFUSED", "1");
    });
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(GRANITE).unwrap())
}

fn argmax(v: &[f64]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

#[test]
fn router_gates_are_a_top_k_softmax() {
    let _g = serial();
    init();
    let p = public();
    let moe = p.transformer.cfg.moe.expect("granite is a MoE");
    assert_eq!((moe.experts, moe.top_k), (32, 8));
    assert_eq!(p.transformer.cfg.intermediate_size, moe.experts * moe.expert_inter);
    let ids = p.tokenize("Experts are selected per token.").unwrap();
    let x = p.embed_ids(&ids).unwrap();
    let l0 = &p.transformer.layers[0];
    let xn = latent0::model::rms_norm(&x, &l0.mlp_norm, p.transformer.cfg.rms_norm_eps).unwrap();
    let gates = latent0::model::moe_gates(&moe, l0.router.as_ref().unwrap(), &xn).unwrap();
    for row in &gates {
        assert_eq!(row.iter().filter(|w| **w > 0.0).count(), 8);
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }
}

#[test]
fn option_b_private_inference_matches_plaintext_greedy() {
    let _g = serial();
    init();
    let p = public();
    let prompt = "<|start_of_role|>user<|end_of_role|>What is the capital of France?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
    let ids = p.tokenize(prompt).unwrap();
    // plaintext reference: greedy continuation
    let steps = 6;
    let mut cache = p.new_cache();
    let mut lg = p.logits_cached(&ids, &mut cache).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    let mut reference = Vec::new();
    for _ in 0..steps {
        let t = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        reference.push(t);
        lg = p.logits_cached(&[t], &mut cache).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    }
    // private: 3 isolated parties, Shamir 2-of-3, Freivalds on every round, all experts computed
    let mut s = Session::start_shares_full(p, 3, Some(1), false, true, std::time::Duration::ZERO, &[], 2).unwrap();
    let __emb = s.embed(&ids).unwrap();
    let h = s.forward(__emb, 0).unwrap();
    let mut logits = s.lm_head(h.last().unwrap()).unwrap();
    let base: Vec<f64> = p.baseline_logits(&ids).unwrap().to_vec2::<f32>().unwrap().pop().unwrap().into_iter().map(f64::from).collect();
    let max_err = base.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let mut private = Vec::new();
    let mut pos = ids.len();
    for _ in 0..steps {
        let t = argmax(&logits);
        private.push(t);
        let __emb = s.embed(&[t]).unwrap();
        let h = s.forward(__emb, pos).unwrap();
        pos += 1;
        logits = s.lm_head(h.last().unwrap()).unwrap();
    }
    let st = s.finish().unwrap();
    let ss = st.secret_sharing.as_ref().unwrap();
    eprintln!("MoE option B: plaintext {:?} = {:?} | private {:?} = {:?} | max |logit err| {max_err:.4} | rounds {} | mac/Freivalds failures {}", reference, p.decode(&reference), private, p.decode(&private), ss.rounds, ss.mac_failures);
    assert_eq!(private, reference, "private greedy tokens differ from plaintext");
    assert!(max_err < 5e-2, "max logit error {max_err}");
    assert_eq!(ss.mac_failures, 0);
}

/// Attention on the trusted client (the hosted API): QKV and O run in plaintext on the client,
/// the workers compute only the experts (on shares, Freivalds-checked). Exactly 2 rounds per
/// layer instead of 4, and the greedy output still equals the plaintext model's.
#[test]
fn local_attention_halves_moe_rounds_with_identical_greedy_output() {
    let _g = serial();
    init();
    let p = public();
    let prompt = "<|start_of_role|>user<|end_of_role|>What is the capital of France?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
    let ids = p.tokenize(prompt).unwrap();
    let steps = 6;
    let mut cache = p.new_cache();
    let mut lg = p.logits_cached(&ids, &mut cache).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    let mut reference = Vec::new();
    for _ in 0..steps {
        let t = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        reference.push(t);
        lg = p.logits_cached(&[t], &mut cache).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    }
    let la = std::sync::Arc::new(latent0_engine::full::LocalAttention::from_loaded(p).unwrap());
    let nl = p.transformer.cfg.num_hidden_layers;
    let mut s = Session::start_shares_full(p, 3, Some(1), false, true, std::time::Duration::ZERO, &[], 2).unwrap();
    s.set_local_attention(la).unwrap();
    let r0 = s.stats.round_trips;
    let __emb = s.embed(&ids).unwrap();
    let h = s.forward(__emb, 0).unwrap();
    assert_eq!(s.stats.round_trips - r0, 2 * nl, "2 rounds per layer (GU, down)");
    let mut logits = s.lm_head(h.last().unwrap()).unwrap();
    let mut private = Vec::new();
    let mut pos = ids.len();
    for _ in 0..steps {
        let t = argmax(&logits);
        private.push(t);
        let __emb = s.embed(&[t]).unwrap();
        let h = s.forward_fused(__emb, pos).unwrap();
        pos += 1;
        logits = s.lm_head(h.last().unwrap()).unwrap();
    }
    let st = s.finish().unwrap();
    let ss = st.secret_sharing.as_ref().unwrap();
    eprintln!("local attention: plaintext {:?} | private {:?} | rounds {} ({} layers)", p.decode(&reference), p.decode(&private), ss.rounds, nl);
    assert_eq!(private, reference, "private greedy tokens differ from plaintext");
    assert_eq!(ss.mac_failures, 0);
    assert!(ss.cheaters_identified.is_empty());
}
