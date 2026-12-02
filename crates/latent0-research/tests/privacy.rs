//! Privacy-relevant properties: what is (not) in the payload, key handling, key
//! isolation, key diversity, and the measured attack outcome.
use latent0::attacks::{self, AttackerView};
use latent0::key::{PrivateKey, TransformSpec};
use latent0::model::{self, DEFAULT_MODEL_ID};
use latent0::payload::Payload;
use latent0::transform::{Secrets, transform_transformer};
use std::process::Command;

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("latent0-priv-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn payload_has_no_plaintext_ids_or_key() {
    let d = tmpdir("p");
    let text = "A customer has a balance of 85000 euros.";
    let st = Command::new(env!("CARGO_BIN_EXE_latent0-research"))
        .args(["encrypt", text, "--output", "in.latent0"])
        .current_dir(&d)
        .env("LATENT0_KEY", d.join("k/private.key"))
        .status()
        .unwrap();
    assert!(st.success());
    let bytes = std::fs::read(d.join("in.latent0")).unwrap();
    let key = std::fs::read(d.join("k/private.key")).unwrap();
    assert!(!contains(&bytes, text.as_bytes()));
    assert!(!contains(&bytes, b"85000"));
    assert!(!contains(&bytes, &key[10..42]), "seed leaked");
    let public = model::load_public_model(DEFAULT_MODEL_ID).unwrap();
    let ids = public.tokenize(text).unwrap();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    assert!(!contains(&bytes, &id_bytes), "token ids leaked");
    // plaintext embeddings are not in the payload
    let p = Payload::from_bytes(&bytes).unwrap();
    let x = public.embed_ids(&ids).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_ne!(p.data, x);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let m = std::fs::metadata(d.join("k/private.key")).unwrap().permissions().mode() & 0o777;
        assert_eq!(m, 0o600);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn worker_never_sees_key() {
    // The worker child runs with a cleared environment. Its stats line reports
    // whether LATENT0_KEY was visible to it.
    let d = tmpdir("w");
    let k = d.join("k/private.key");
    let run = |a: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_latent0-research")).args(a).current_dir(&d).env("LATENT0_KEY", &k).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    };
    run(&["encrypt", "Hello world", "--output", "in.latent0"]);
    let o = Command::new(env!("CARGO_BIN_EXE_latent0-research"))
        .args(["process", "in.latent0", "out.latent0"])
        .current_dir(&d)
        .env("LATENT0_KEY", &k)
        .output()
        .unwrap();
    assert!(o.status.success());
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(stdout.contains("Processor saw private key: no"), "{stdout}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn different_keys_different_payloads_same_prediction() {
    let public = model::load_public_model(DEFAULT_MODEL_ID).unwrap();
    let ids = public.tokenize("The capital of Finland is").unwrap();
    let x = public.embed_ids(&ids).unwrap();
    let mut preds = Vec::new();
    let mut payloads = Vec::new();
    for _ in 0..3 {
        let key = PrivateKey::generate(TransformSpec::default());
        let s = Secrets::derive(&key, &public.transformer);
        let t = transform_transformer(&public.transformer, &s).unwrap();
        let xp = s.forward_rows(&x).unwrap();
        let h = s.inverse_rows(&t.forward_hidden(&xp).unwrap()).unwrap();
        let l = public.logits_from_hidden(&h).unwrap();
        preds.push(l.get(ids.len() - 1).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap());
        payloads.push(xp.flatten_all().unwrap().to_vec1::<f32>().unwrap());
    }
    assert!(preds.windows(2).all(|w| w[0] == w[1]));
    for i in 0..3 {
        for j in (i + 1)..3 {
            let diff: f32 = payloads[i].iter().zip(&payloads[j]).map(|(a, b)| (a - b).powi(2)).sum();
            assert!(diff.sqrt() > 1.0);
        }
    }
}

/// Documents the NEGATIVE result: the processor-side attacker recovers the prompt.
#[test]
fn attacks_recover_prompt() {
    let public = model::load_public_model(DEFAULT_MODEL_ID).unwrap();
    let ids = public.tokenize("A customer has a balance of 85000 euros.").unwrap();
    let key = PrivateKey::generate(TransformSpec::default());
    let s = Secrets::derive(&key, &public.transformer);
    let t = transform_transformer(&public.transformer, &s).unwrap();
    let xp = s.forward_rows(&public.embed_ids(&ids).unwrap()).unwrap();
    let view = AttackerView { payload: &xp, transformed: &t, public: &public, known_pairs: None };
    let emb = attacks::Table::new(public.embed.clone()).unwrap();
    // A: naive inversion fails
    let a = attacks::attack_a_direct_inversion(&view, &emb).unwrap();
    assert!(a.recovered_tokens.unwrap() != ids);
    // B1: geometry alone (no key, no weights) recovers everything
    let flat = public.embed.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = attacks::attack_b_geometry(&view, &flat, 576).unwrap();
    assert_eq!(b[0].recovered_tokens.as_ref().unwrap(), &ids);
    // D2: public-weight key recovery
    let d2 = attacks::attack_d2_invariant_weights(&view, &emb).unwrap();
    assert_eq!(d2.recovered_tokens.as_ref().unwrap(), &ids);
    let q = d2.q_estimate.unwrap();
    let err: f64 = q.iter().zip(&s.q).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt() / (576f64).sqrt();
    assert!(err < 1e-3, "key error {err}");
}
