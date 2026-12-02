//! Multimodal (VLM) private inference: SmolVLM-256M-Instruct. The vision tower and connector
//! run on the client (the image never leaves it); the text decoder runs on isolated parties as
//! Shamir shares with Freivalds checks. Synthetic test images only.

use latent0_engine::full::Session;
use std::sync::OnceLock;

const VLM: &str = "HuggingFaceTB/SmolVLM-256M-Instruct";

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe {
        std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks"));
        std::env::set_var("LATENT0_MODEL", VLM);
    });
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(VLM).unwrap())
}

/// A synthetic picture: a filled disk of `rgb` on a white background.
fn disk(rgb: [u8; 3]) -> (Vec<u8>, usize, usize) {
    let (w, h) = (256usize, 256usize);
    let mut px = vec![255u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f32 - 128.0, y as f32 - 128.0);
            if dx * dx + dy * dy < 80.0 * 80.0 {
                px[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&rgb);
            }
        }
    }
    (px, w, h)
}

fn prompt(p: &latent0::model::PublicModel, question: &str) -> Vec<u32> {
    let vlm = p.transformer.cfg.vlm.as_ref().unwrap();
    let text = format!("<|im_start|>User:{}{question}<end_of_utterance>\nAssistant:", latent0::vision::image_prompt_tokens(vlm));
    p.tokenize(&text).unwrap()
}

fn greedy_plain(p: &latent0::model::PublicModel, x: &candle_core::Tensor, steps: usize) -> Vec<u32> {
    let mut cache = p.new_cache();
    let h = p.transformer.forward_cached(x, &mut cache).unwrap();
    let mut lg = p.logits_from_hidden(&h).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    let mut out = Vec::new();
    for _ in 0..steps {
        let t = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        out.push(t);
        lg = p.logits_cached(&[t], &mut cache).unwrap().to_vec2::<f32>().unwrap().pop().unwrap();
    }
    out
}

#[test]
fn image_tokens_and_embedding_shapes() {
    let _g = serial();
    init();
    let p = public();
    let vlm = p.transformer.cfg.vlm.clone().expect("SmolVLM is a VLM");
    assert_eq!(vlm.image_tokens(), 64);
    let enc = p.load_vision().unwrap();
    let (px, w, h) = disk([220, 20, 20]);
    let emb = enc.embed_rgb(&px, w, h).unwrap();
    assert_eq!(emb.dims2().unwrap(), (64, p.transformer.cfg.hidden_size));
    let ids = prompt(p, "What color is the circle?");
    assert_eq!(ids.iter().filter(|t| **t == vlm.image_token_id).count(), 64);
    // the image changes the input: different pictures give different embeddings
    let (px2, _, _) = disk([20, 20, 220]);
    let emb2 = enc.embed_rgb(&px2, w, h).unwrap();
    let diff = (emb - emb2).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    assert!(diff > 1e-3);
}

#[test]
fn private_vlm_decoder_matches_plaintext_and_sees_the_image() {
    let _g = serial();
    init();
    let p = public();
    let enc = p.load_vision().unwrap();
    let ids = prompt(p, "What color is the circle? Answer with one word.");
    let steps = 6;
    let mut answers = Vec::new();
    for rgb in [[220u8, 20, 20], [20, 20, 220]] {
        let (px, w, h) = disk(rgb);
        let img = enc.embed_rgb(&px, w, h).unwrap();
        let x = p.embed_ids_with_image(&ids, Some(&img)).unwrap();
        let reference = greedy_plain(p, &x, steps);
        // private decoder: 3 parties, Shamir 2-of-3, Freivalds
        let mut s = Session::start_shares_full(p, 3, Some(1), false, true, std::time::Duration::ZERO, &[], 2).unwrap();
        let xs: Vec<Vec<f64>> = x.to_vec2::<f32>().unwrap().into_iter().map(|r| r.into_iter().map(f64::from).collect()).collect();
        let h = s.forward_fused(xs, 0).unwrap();
        let mut logits = s.lm_head(h.last().unwrap()).unwrap();
        let mut private = Vec::new();
        let mut pos = ids.len();
        for _ in 0..steps {
            let t = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            private.push(t);
            let __emb = s.embed(&[t]).unwrap();
            let h = s.forward_fused(__emb, pos).unwrap();
            pos += 1;
            logits = s.lm_head(h.last().unwrap()).unwrap();
        }
        let st = s.finish().unwrap();
        let ss = st.secret_sharing.as_ref().unwrap();
        eprintln!("VLM {rgb:?}: plaintext {:?} | private {:?} | rounds {} | check failures {}", p.decode(&reference), p.decode(&private), ss.rounds, ss.mac_failures);
        assert_eq!(private, reference, "private VLM tokens differ from plaintext");
        assert_eq!(ss.mac_failures, 0);
        answers.push(p.decode(&private).to_lowercase());
    }
    assert_ne!(answers[0], answers[1], "the answer must depend on the image");
    assert!(answers[0].contains("red"), "red disk answered {:?}", answers[0]);
    assert!(answers[1].contains("blue"), "blue disk answered {:?}", answers[1]);
}
