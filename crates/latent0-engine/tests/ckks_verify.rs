//! Experiment 6, phase 10 (proof of concept): one VERIFIABLE encrypted q_proj.
//!
//! The CKKS server computes Enc(W x) homomorphically. The data owner (who holds the
//! secret key and knows x) decrypts y and checks it against the coordinator's committed
//! weights with an approximate Freivalds test on secret Gaussian vectors r:
//!     |rᵀ y − (rᵀ W_committed) x| ≤ τ.
//! This is NOT a zero-knowledge proof (a third party cannot check it), and CKKS is
//! approximate, so deviations below the noise floor τ go undetected. It does reject a
//! server that used modified weights of any meaningful size, at O(rows + cols) client
//! cost per check after a one-off rᵀW.

use latent0_engine::engine::{Client, Server, galois_elements, operand_layout};

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn verifiable_ckks_q_proj_rejects_modified_weights() {
    let p = latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap();
    let l = &p.transformer.layers[0];
    let g = l.attn_norm.to_vec1::<f32>().unwrap();
    let q = l.q.to_vec2::<f32>().unwrap();
    let (rows, cols) = (q.len(), q[0].len());
    // committed matrix: q_proj with the RMSNorm gain folded (as the server encodes it)
    let w: Vec<f32> = q.iter().flat_map(|r| r.iter().zip(&g).map(|(a, b)| a * b)).collect();
    let commitment = latent0_engine::registry::digest_str(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let ids = p.tokenize("The capital of Finland is").unwrap();
    let e = p.embed.get(ids[3] as usize).unwrap().to_vec1::<f32>().unwrap();
    let rmsx = (e.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / cols as f64 + 1e-5).sqrt();
    let x: Vec<f64> = e.iter().map(|v| *v as f64 / rmsx).collect();

    let mut client = Client::new([3u8; 32]);
    let keys = client.rotation_keys(&galois_elements(&[operand_layout(rows, cols, 2)])).unwrap();
    let server = Server::new(&keys).unwrap();

    // client-side verifier: k secret unit Gaussian vectors, rᵀW from the COMMITTED weights
    use rand::RngExt;
    let mut rng = rand::rng();
    let k = 4;
    let rs: Vec<Vec<f64>> = (0..k)
        .map(|_| {
            let v: Vec<f64> = (0..rows).map(|_| {
                // Box–Muller
                let (u1, u2): (f64, f64) = (rng.random::<f64>().max(1e-12), rng.random::<f64>());
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            }).collect();
            let n = norm(&v);
            v.into_iter().map(|a| a / n).collect()
        })
        .collect();
    let rws: Vec<Vec<f64>> = rs.iter().map(|r| (0..cols).map(|c| (0..rows).map(|i| r[i] * w[i * cols + c] as f64).sum()).collect()).collect();
    let residual = |y: &[f64]| -> f64 {
        rs.iter().zip(&rws).map(|(r, rw)| {
            let a: f64 = r.iter().zip(y).map(|(a, b)| a * b).sum();
            let b: f64 = rw.iter().zip(&x).map(|(a, b)| a * b).sum();
            (a - b).abs()
        }).fold(0.0, f64::max)
    };
    let run = |wm: &[f32]| -> (Vec<f64>, f64) {
        let lin = server.linear(wm, rows, cols).unwrap();
        let mut c = Client::new([3u8; 32]);
        let cts = c.encrypt(&x).unwrap();
        let t = std::time::Instant::now();
        let out = server.apply(&lin, cts).unwrap();
        let s = t.elapsed().as_secs_f64();
        (c.decrypt(&out, rows).unwrap(), s)
    };
    let (y, server_s) = run(&w);
    let honest = residual(&y);
    let tau = 1e-3;
    println!("commitment {commitment}; honest residual {honest:.2e} (τ = {tau:.0e}); server matvec {server_s:.2}s");
    assert!(honest < tau, "honest CKKS result must pass ({honest})");
    let t = std::time::Instant::now();
    std::hint::black_box(residual(std::hint::black_box(&y)));
    println!("client check: {:.1} µs per verification (after a one-off rᵀW)", t.elapsed().as_secs_f64() * 1e6);

    // a server that encodes modified weights
    let mean_abs = w.iter().map(|v| v.abs() as f64).sum::<f64>() / w.len() as f64;
    let mut cases: Vec<(String, Vec<f32>, bool)> = Vec::new();
    let mut w1 = w.clone();
    w1[7 * cols + 11] += 50.0 * mean_abs as f32;
    cases.push(("one weight +50x mean |w|".into(), w1, true));
    let mut w2 = w.clone();
    for c in 0..cols {
        w2[5 * cols + c] *= 1.5;
    }
    cases.push(("one row scaled 1.5x (wrong quantisation scale)".into(), w2, true));
    let mut w3 = w.clone();
    for (i, v) in w3.iter_mut().enumerate() {
        if i % 97 == 0 {
            *v = -*v;
        }
    }
    cases.push(("1% of weights sign-flipped".into(), w3, true));
    let mut w4 = w.clone();
    w4[3] += 1e-6;
    cases.push(("one weight +1e-6 (below the CKKS noise floor)".into(), w4, false));
    for (what, wm, should) in cases {
        let (yb, _) = run(&wm);
        let r = residual(&yb);
        println!("{what}: residual {r:.2e} -> {}", if r > tau { "REJECTED" } else { "accepted" });
        assert_eq!(r > tau, should, "{what}: residual {r}");
    }
}
