//! One secret-sharing worker's throughput when it batches decode steps of B concurrent
//! sessions into each pass over the weights (shares of different sessions are independent
//! uniform data, so batching does not affect privacy). Full fused SmolLM2 decode step with MAC.
use latent0_engine::ss::{P, apply_op, party_matrices};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let public = latent0::model::load_public_model(&latent0_engine::model_id())?;
    let mats = party_matrices(&public)?;
    let nl = public.transformer.cfg.num_hidden_layers;
    let (d, inter) = (public.transformer.cfg.hidden_size, public.transformer.cfg.intermediate_size);
    let qkv = mats[0][0].rows;
    drop(public);
    println!("worker threads: {}", rayon::current_num_threads());
    for b in [1usize, 2, 4, 8, 16, 32, 64] {
        let mac = std::env::var("MAC").map(|v| v != "0").unwrap_or(true);
        let n = if mac { 2 * b } else { b }; // value (+ MAC) shares; Freivalds needs no extra worker work
        let rnd = |len: usize| -> Vec<u64> { (0..len).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect() };
        let t = Instant::now();
        let reps = if b >= 16 { 1 } else { 3 };
        for _ in 0..reps {
            std::hint::black_box(apply_op(&mats, nl, 0, 0, &rnd(n * d), n)?);
            for layer in 0..nl {
                std::hint::black_box(apply_op(&mats, nl, layer, 4, &rnd(n * (d + d)), n)?);
                if layer + 1 < nl {
                    std::hint::black_box(apply_op(&mats, nl, layer, 5, &rnd(n * (inter + d)), n)?);
                } else {
                    std::hint::black_box(apply_op(&mats, nl, layer, 3, &rnd(n * inter), n)?);
                }
            }
            std::hint::black_box(apply_op(&mats, nl, nl, 0, &rnd(n * d), n)?);
        }
        let step = t.elapsed().as_secs_f64() / reps as f64;
        let _ = qkv;
        println!("batch {b:>3} sessions: decode step {:>7.1} ms  => {:>6.1} tokens/s per worker  ({:.1} ms/token)", step * 1e3, b as f64 / step, step * 1e3 / b as f64);
    }
    Ok(())
}
