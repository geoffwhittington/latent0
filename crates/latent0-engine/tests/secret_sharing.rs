//! Experiment 5 attacks: what a secret-sharing party (or coalition) can learn, and
//! whether tampering/replay is caught by the linear MAC.

use latent0_engine::ss::{self, P};
use std::sync::OnceLock;

/// Tests in this file spawn party processes that inherit process-wide env vars (e.g. the
/// transcript directory), so they must not run concurrently.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) });
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

/// Embedding-inversion attack (nearest normalised vocabulary vector) on what a party sees.
fn invert(vecs: &[Vec<f64>]) -> Vec<u32> {
    let p = public();
    let e = p.embed.to_vec2::<f32>().unwrap();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let en: Vec<f64> = e.iter().map(|r| r.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()).collect();
    vecs.iter()
        .map(|v| {
            let nv = norm(v);
            (0..e.len())
                .max_by(|&a, &b| {
                    let ca: f64 = e[a].iter().zip(v).map(|(x, y)| *x as f64 * y).sum::<f64>() / (en[a] * nv);
                    let cb: f64 = e[b].iter().zip(v).map(|(x, y)| *x as f64 * y).sum::<f64>() / (en[b] * nv);
                    ca.partial_cmp(&cb).unwrap()
                })
                .unwrap() as u32
        })
        .collect()
}

#[test]
fn single_share_reveals_nothing_but_all_shares_do() {
    let _g = serial();
    let p = public();
    let text = "A customer has a balance of 85000 euros.";
    let ids = p.tokenize(text).unwrap();
    let e = p.embed_ids(&ids).unwrap().to_vec2::<f32>().unwrap();
    let xs: Vec<Vec<f64>> = e.iter().map(|r| r.iter().map(|v| *v as f64).collect()).collect();
    let fx = ss::act_frac(&xs, 576);
    let mut rng = rand::rng();
    let mut views: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 3];
    let mut sums: Vec<Vec<f64>> = Vec::new();
    for x in &xs {
        let enc: Vec<u64> = x.iter().map(|v| ss::encode(*v, fx)).collect();
        // 3 shares, as the client generates them
        let s1: Vec<u64> = enc.iter().map(|_| rand::Rng::next_u64(&mut rng) % P).collect();
        let s2: Vec<u64> = enc.iter().map(|_| rand::Rng::next_u64(&mut rng) % P).collect();
        let s3: Vec<u64> = enc.iter().zip(&s1).zip(&s2).map(|((v, a), b)| ss::sub(ss::sub(*v, *a), *b)).collect();
        // what a party "sees": its share decoded with the (even correctly guessed) scale
        for (k, s) in [&s1, &s2, &s3].iter().enumerate() {
            views[k].push(s.iter().map(|v| ss::to_signed(*v) as f64 * 2f64.powi(-fx)).collect());
        }
        let all: Vec<f64> = (0..576).map(|k| ss::to_signed(ss::add(ss::add(s1[k], s2[k]), s3[k])) as f64 * 2f64.powi(-fx)).collect();
        sums.push(all);
    }
    let truth = ids.clone();
    for (k, v) in views.iter().enumerate() {
        let rec = invert(v);
        let acc = rec.iter().zip(&truth).filter(|(a, b)| a == b).count();
        assert!(acc <= 1, "party {k} recovered {acc}/{} tokens from one share", truth.len());
    }
    // pairs of parties (n-1 = 2 colluding): still uniform
    let pair: Vec<Vec<f64>> = views[0].iter().zip(&views[1]).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect()).collect();
    let acc = invert(&pair).iter().zip(&truth).filter(|(a, b)| a == b).count();
    assert!(acc <= 1, "2 of 3 colluding parties recovered {acc} tokens");
    // all 3 colluding: complete recovery (the stated trust assumption)
    let rec = invert(&sums);
    assert_eq!(rec, truth, "all parties together must be able to reconstruct (sanity)");
}

#[test]
fn full_model_mac_catches_tampering_and_replay() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    // honest run with MAC: correct next token
    let mut s = latent0_engine::full::Session::start_shares(p, 2, true, std::time::Duration::ZERO, &[], 0).unwrap();
    let __emb = s.embed(&ids).unwrap();
    let h = s.forward(__emb, 0).unwrap();
    let logits = s.lm_head(h.last().unwrap()).unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let c = latent0_engine::full::compare(p, &base, &logits, ids.len() - 1);
    assert!(c.top1_match && c.top10_overlap >= 0.9, "{c:?}");
    s.finish().unwrap();
    for mode in ["tamper", "tamper-both", "replay"] {
        let mut s = latent0_engine::full::Session::start_shares(p, 2, true, std::time::Duration::ZERO, &[(1, mode.to_string())], 0).unwrap();
        let __emb = s.embed(&ids).unwrap();
        let r = s.forward(__emb, 0);
        assert!(r.is_err() && r.unwrap_err().to_string().contains("MAC check failed"), "{mode} not detected");
    }
    // without the MAC the tampering silently corrupts the computation
    let mut s = latent0_engine::full::Session::start_shares(p, 2, false, std::time::Duration::ZERO, &[(1, "tamper".into())], 0).unwrap();
    let __emb = s.embed(&ids).unwrap();
    assert!(s.forward(__emb, 0).is_ok(), "no MAC => undetected");
}

/// Distinguishing attack: can one party tell WHICH of two inputs it is processing?
/// Collect party-0 shares of many rounds for input A (a real prompt) and input B
/// (all zeros), and test several statistics; all must be indistinguishable.
#[test]
fn shares_are_indistinguishable_and_never_repeat() {
    let _g = serial();
    let p = public();
    let ids = p.tokenize("A customer has a balance of 85000 euros.").unwrap();
    let e = p.embed_ids(&ids).unwrap().to_vec2::<f32>().unwrap();
    let xa: Vec<f64> = e[6].iter().map(|v| *v as f64).collect();
    let xb = vec![0.0f64; 576];
    let fx = ss::act_frac(&[xa.clone()], 576);
    let mut rng = rand::rng();
    // uses the production sharing function; looks at what party 0 AND party 1 receive
    let collect = |x: &[f64], rng: &mut rand::rngs::ThreadRng| -> Vec<u64> {
        let enc: Vec<u64> = x.iter().map(|v| ss::encode(*v, fx)).collect();
        let mut out = Vec::new();
        for r in 0..400 {
            let sh = ss::make_shares(rng, &enc, 2);
            out.extend_from_slice(&sh[r % 2]);
        }
        out
    };
    let a = collect(&xa, &mut rng);
    let b = collect(&xb, &mut rng);
    // 1) chi-square uniformity of the top 6 bits (64 buckets), both inputs
    for (name, v) in [("A", &a), ("B", &b)] {
        let mut h = [0f64; 64];
        for x in v.iter() {
            h[(x >> 55) as usize] += 1.0;
        }
        let expct = v.len() as f64 / 64.0;
        let chi: f64 = h.iter().map(|o| (o - expct).powi(2) / expct).sum();
        // 63 dof: 99.9th percentile ≈ 103
        assert!(chi < 103.0, "input {name}: shares not uniform (chi2 = {chi})");
    }
    // 2) best single-feature distinguisher: mean, low-bit parity, sign-region frequency
    let feat = |v: &[u64]| -> [f64; 3] {
        let n = v.len() as f64;
        [
            v.iter().map(|x| *x as f64 / P as f64).sum::<f64>() / n,
            v.iter().filter(|x| *x & 1 == 1).count() as f64 / n,
            v.iter().filter(|x| **x > P / 2).count() as f64 / n,
        ]
    };
    let (fa, fb) = (feat(&a), feat(&b));
    for k in 0..3 {
        // standard error for n = 230k uniform samples is ~0.0006-0.001; allow 5 sigma
        assert!((fa[k] - fb[k]).abs() < 0.005, "feature {k} distinguishes A from B: {} vs {}", fa[k], fb[k]);
    }
    // 3) randomness is never reused across rounds/requests
    let mut seen = std::collections::HashSet::new();
    let dup = a.iter().chain(b.iter()).filter(|x| !seen.insert(**x)).count();
    assert_eq!(dup, 0, "{dup} repeated share values (randomness reuse)");
}

#[test]
fn freivalds_check_catches_tampering_with_1x_worker_cost() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let mut s = latent0_engine::full::Session::start_shares_with(p, 2, false, true, std::time::Duration::ZERO, &[], 0).unwrap();
    let e = s.embed(&ids).unwrap();
    let h = s.forward_fused(e, 0).unwrap();
    let logits = s.lm_head(h.last().unwrap()).unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    assert!(latent0_engine::full::compare(p, &base, &logits, ids.len() - 1).top1_match);
    s.finish().unwrap();
    for mode in ["tamper", "replay"] {
        let mut s = latent0_engine::full::Session::start_shares_with(p, 2, false, true, std::time::Duration::ZERO, &[(0, mode.to_string())], 0).unwrap();
        let e = s.embed(&ids).unwrap();
        let r = s.forward_fused(e, 0);
        assert!(r.is_err() && r.unwrap_err().to_string().contains("Freivalds check failed"), "{mode} not detected");
    }
}

/// ATTACK on our own integrity design: a party applying a different but LINEAR map
/// (tampered weights 2·W) consistently to its value and MAC shares.
/// * ONE deviating party: caught by the α-MAC too (its value share and MAC share are
///   independent sharings, so its error terms are not α-related).
/// * ALL parties deviating identically (collusion, or every worker running a wrong model
///   version): W'(αx) = αW'(x) passes the α-MAC; Freivalds (rᵀW from the CORRECT weights) catches it.
#[test]
fn consistent_wrong_weights_pass_alpha_mac_but_not_freivalds() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let run = |mac: bool, frei: bool, bad: &[(usize, String)]| {
        let mut s = latent0_engine::full::Session::start_shares_with(p, 2, mac, frei, std::time::Duration::ZERO, bad, 0).unwrap();
        let e = s.embed(&ids).unwrap();
        s.forward_fused(e, 0).and_then(|h| s.lm_head(h.last().unwrap()))
    };
    let one = vec![(1usize, "linear".to_string())];
    let all = vec![(0usize, "linear".to_string()), (1usize, "linear".to_string())];
    assert!(run(true, false, &one).is_err(), "α-MAC must catch ONE party's linear deviation");
    assert!(run(false, true, &one).is_err(), "Freivalds must catch ONE party's linear deviation");
    let lg = run(true, false, &all).expect("α-MAC cannot see an identical linear deviation by ALL parties");
    let c = latent0_engine::full::compare(p, &base, &lg, ids.len() - 1);
    assert!(c.max_abs_logit_err > 0.5, "output is corrupted (err {})", c.max_abs_logit_err);
    let r = run(false, true, &all);
    assert!(r.is_err() && r.unwrap_err().to_string().contains("Freivalds"), "Freivalds must catch it");
}

/// Consumer hardware is unreliable: with Shamir t-of-n the client reconstructs from the
/// first t+1 answers, so a straggling (or dead) worker costs nothing. Privacy: any t
/// parties learn nothing (t = 1 here).
#[test]
fn shamir_tolerates_a_straggler() {
    let _g = serial();
    init();
    unsafe { std::env::set_var("LATENT0_SLOW_MS", "2000") };
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let t0 = std::time::Instant::now();
    let mut s = latent0_engine::full::Session::start_shares_full(p, 3, Some(1), false, true, std::time::Duration::ZERO, &[(1, "slow".into())], 0).unwrap();
    let e = s.embed(&ids).unwrap();
    let h = s.forward_fused(e, 0).unwrap();
    let lg = s.lm_head(h.last().unwrap()).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    assert!(latent0_engine::full::compare(p, &base, &lg, ids.len() - 1).top1_match);
    let st = s.finish().unwrap();
    // 62 rounds x 2 s would be > 2 minutes if the client waited for the straggler
    assert!(dt < 60.0, "client waited for the straggler ({dt:.1}s)");
    let _ = st;
    // Shamir shares: any single share is uniform; any t+1 = 2 reconstruct
    let mut rng = rand::rng();
    let v: Vec<u64> = (0..64).map(|i| ss::encode(i as f64 * 0.5 - 3.0, 20)).collect();
    let sh = ss::make_shamir_shares(&mut rng, &v, 3, 1);
    for pair in [[0usize, 1], [0, 2], [1, 2]] {
        let c = ss::lagrange_at_zero(&pair);
        let rec: Vec<u64> = (0..64).map(|k| ss::add(ss::mul(c[0], sh[pair[0]][k]), ss::mul(c[1], sh[pair[1]][k]))).collect();
        assert_eq!(rec, v);
    }
}

/// Byte-level inspection of everything each party received during a full private
/// forward pass + generation: no prompt text, no token ids, no plaintext activations
/// (fixed-point field encodings or f64/f32) of the input embeddings.
#[test]
fn party_transcripts_contain_no_plaintext() {
    let _g = serial();
    init();
    let p = public();
    let text = "A customer has a balance of 85000 euros.";
    let ids = p.tokenize(text).unwrap();
    let contains = |hay: &[u8], n: &[u8]| hay.windows(n.len()).any(|w| w == n);
    for full_shares in [false, true] {
        let dir = std::env::temp_dir().join(format!("l0ss-tr-{}-{full_shares}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let first = dir.join("first-round.bin");
        unsafe {
            std::env::set_var("LATENT0_SS_DEBUG_FIRST_ROUND", &first);
            std::env::set_var("LATENT0_SS_TRANSCRIPT_DIR", &dir);
            if full_shares {
                std::env::set_var("LATENT0_SS_FULL_SHARES", "1");
            } else {
                std::env::remove_var("LATENT0_SS_FULL_SHARES");
            }
        }
        let mut s = latent0_engine::full::Session::start_shares_full(p, 3, None, false, true, std::time::Duration::ZERO, &[], 0).unwrap();
        let e = s.embed(&ids).unwrap();
        let h = s.forward_fused(e.clone(), 0).unwrap();
        let _ = s.lm_head(h.last().unwrap()).unwrap();
        let st = s.finish().unwrap();
        unsafe {
            std::env::remove_var("LATENT0_SS_TRANSCRIPT_DIR");
            std::env::remove_var("LATENT0_SS_FULL_SHARES");
            std::env::remove_var("LATENT0_SS_DEBUG_FIRST_ROUND");
        }
        let xs: Vec<Vec<f64>> = e.iter().map(|v| { let r = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + 1e-5).sqrt(); v.iter().map(|x| x / r).collect() }).collect();
        // the client's actual activation scale depends on the weight format (16-bit per-row
        // by default, 20-bit with LATENT0_SS_I32) and the activation precision cap: search for
        // the encodings at ALL these scales
        // the client scales each token separately (a BOS outlier does not cost the other tokens
        // precision): search for every token's own scale as well as the batch-wide ones
        let tok_fx: Vec<i32> = (0..xs.len()).map(|t| ss::act_frac_wb(&xs[t..t + 1], 576, 15).min(ss::act_cap(&xs[t..t + 1]))).collect();
        let mut fxs = vec![ss::act_frac_wb(&xs, 576, 15).min(ss::act_cap(&xs)), ss::act_frac_wb(&xs, 576, 15), ss::act_frac_wb(&xs, 576, 20)];
        fxs.extend(tok_fx.iter().copied());
        fxs.sort_unstable();
        fxs.dedup();
        // POSITIVE CONTROL: the bytes we search for are exactly what the client encoded in round 0
        let actual = std::fs::read(&first).unwrap();
        let ours: Vec<u8> = xs.iter().zip(&tok_fx).flat_map(|(x, fx)| x.iter().flat_map(move |v| ss::encode(*v, *fx).to_le_bytes())).collect();
        assert_eq!(actual, ours, "search patterns must match the client's real encoding");
        let sizes: Vec<usize> = (0..3).map(|i| std::fs::metadata(dir.join(format!("party-{i}.bin"))).unwrap().len() as usize).collect();
        if full_shares {
            assert!(sizes.iter().all(|s| *s > 1_000_000), "{sizes:?}");
        } else {
            // seeded: parties 0,1 receive only seeds; party 2 the correction share
            assert!(sizes[0] < sizes[2] / 20 && sizes[1] < sizes[2] / 20, "{sizes:?}");
        }
        let _ = st;
        for i in 0..3 {
            let t = std::fs::read(dir.join(format!("party-{i}.bin"))).unwrap();
            assert!(!contains(&t, text.as_bytes()) && !contains(&t, b"85000"));
            let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert!(!contains(&t, &id_bytes));
            for x in &xs {
                for k in (0..570).step_by(41) {
                    for &fx in &fxs {
                        let enc: Vec<u8> = x[k..k + 3].iter().flat_map(|v| ss::encode(*v, fx).to_le_bytes()).collect();
                        assert!(!contains(&t, &enc), "party {i}: plaintext field encoding found");
                    }
                    assert!(!contains(&t, &x[k].to_le_bytes()), "party {i}: plaintext f64 found");
                }
            }
        }
    }
}

/// Shamir + Freivalds: a cheating party is IDENTIFIED (for reputation/slashing) and the
/// round is recovered from a consistent subset of answers without re-running.
#[test]
fn shamir_identifies_and_excludes_cheater() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    for (n, t, bad) in [(3usize, 1usize, 1usize), (4, 2, 3)] {
        let mut s = latent0_engine::full::Session::start_shares_full(p, n, Some(t), false, true, std::time::Duration::ZERO, &[(bad, "tamper".into())], 0).unwrap();
        let e = s.embed(&ids).unwrap();
        let h = s.forward_fused(e, 0).expect("round recovered from honest subset");
        let lg = s.lm_head(h.last().unwrap()).unwrap();
        assert!(latent0_engine::full::compare(p, &base, &lg, ids.len() - 1).top1_match);
        let st = s.finish().unwrap();
        let ss = st.secret_sharing.unwrap();
        assert_eq!(ss.cheaters_identified, vec![bad], "n={n} t={t}");
        assert!(ss.rounds_recovered >= 1);
    }
}

/// A worker process that dies mid-session (consumer machine goes offline): with Shamir
/// t=2 of n=4 the session continues on the remaining parties without stalling.
#[test]
fn shamir_survives_worker_death() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let mut s = latent0_engine::full::Session::start_shares_full(p, 4, Some(2), false, true, std::time::Duration::ZERO, &[(0, "die-after-10".into())], 0).unwrap();
    let e = s.embed(&ids).unwrap();
    let h = s.forward_fused(e, 0).expect("session survives a dead worker");
    let lg = s.lm_head(h.last().unwrap()).unwrap();
    assert!(latent0_engine::full::compare(p, &base, &lg, ids.len() - 1).top1_match);
    s.finish().unwrap();
}

/// The limb kernels are EXACT: compare against a naive i128 reference on random
/// full-range field elements, for both weight formats and awkward shapes.
#[test]
fn limb_kernels_are_exact() {
    let _g = serial();
    use rand::Rng as _;
    let mut rng = rand::rng();
    for &(rows, cols, n) in &[(37usize, 77usize, 1usize), (64, 576, 2), (19, 1536, 3), (8, 8192, 5)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| (rng.next_u32() as f32 / u32::MAX as f32 - 0.5) * 3.0).collect();
        let s: Vec<u64> = (0..n * cols).map(|_| rng.next_u64() % P).collect();
        for q in [ss::QMatrix::new_rows16(&w, rows, cols).unwrap()] {
            let got = q.apply(&s, n).unwrap();
            for t in 0..n {
                for r in 0..rows {
                    let mut acc: i128 = 0;
                    for c in 0..cols {
                        acc += q.get(r, c) as i128 * s[t * cols + c] as i128;
                    }
                    let want = acc.rem_euclid(P as i128) as u64;
                    assert_eq!(got[t * rows + r], want, "rows {rows} cols {cols} n {n} t {t} r {r}");
                }
            }
        }
        if cols < 4096 {
            let q = ss::QMatrix::new(&w, rows, cols).unwrap();
            let got = q.apply(&s, n).unwrap();
            for t in 0..n {
                for r in 0..rows {
                    let acc: i128 = (0..cols).map(|c| q.get(r, c) as i128 * s[t * cols + c] as i128).sum();
                    assert_eq!(got[t * rows + r], acc.rem_euclid(P as i128) as u64);
                }
            }
        }
    }
}

/// Masked-relay aggregation: parties chain their (masked) output shares, the client
/// downloads ONE vector regardless of n; tampering anywhere in the chain is still caught.
#[test]
fn masked_relay_correct_and_verified() {
    let _g = serial();
    init();
    unsafe { std::env::set_var("LATENT0_SS_RELAY", "1") };
    let p = public();
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let base = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let run = |n: usize, bad: &[(usize, String)]| {
        let mut s = latent0_engine::full::Session::start_shares_full(p, n, None, false, true, std::time::Duration::ZERO, bad, 0).unwrap();
        let e = s.embed(&ids).unwrap();
        let r = s.forward_fused(e, 0).and_then(|h| s.lm_head(h.last().unwrap()));
        let st = if r.is_ok() { s.finish().ok() } else { None };
        (r, st)
    };
    let (r2, st2) = run(2, &[]);
    let (r3, st3) = run(3, &[]);
    for r in [&r2, &r3] {
        assert!(latent0_engine::full::compare(p, &base, r.as_ref().unwrap(), ids.len() - 1).top1_match);
    }
    let (d2, d3) = (st2.unwrap().bytes_down, st3.unwrap().bytes_down);
    assert!((d3 as f64) < 1.05 * d2 as f64, "client download must not grow with n: {d2} vs {d3}");
    let (bad, _) = run(3, &[(1, "tamper".into())]);
    unsafe { std::env::remove_var("LATENT0_SS_RELAY") };
    assert!(bad.is_err() && bad.unwrap_err().to_string().contains("Freivalds"));
}
