//! Time the worker's exact share kernel on the registered verified model (one thread).
//!   cargo +nightly run --release --example kernel_bench
use latent0_engine::registry;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let store = registry::Store::open(std::path::Path::new(".latent0-registry"))?;
    let model = latent0_engine::model_id();
    let digest = store.resolve(&registry::alias(&model, true, false))?;
    let man = store.load_verified(&digest)?;
    let mut mats = Vec::new();
    registry::stream_kernel(&man, None, |d| registry::read_store_payload(&store, &man, d), |_, m| {
        mats.push(m);
        Ok(())
    })?;
    let p = latent0_engine::ss::P;
    let t = Instant::now();
    let mut sum = 0i64;
    for layer in &mats {
        for q in layer {
            sum += q.w16.iter().map(|&x| x as i64).sum::<i64>();
        }
    }
    println!("stream floor: {:.1} ms to read all i16 weights once ({sum})", t.elapsed().as_secs_f64() * 1e3);
    for n in [1usize, 4, 32] {
        let mut total = 0f64;
        let mut elems = 0usize;
        for layer in &mats {
            for q in layer {
                let s: Vec<u64> = (0..q.cols * n).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % p).collect();
                let t = Instant::now();
                let y = q.apply(&s, n)?;
                total += t.elapsed().as_secs_f64();
                elems += q.rows * q.cols;
                std::hint::black_box(y);
            }
        }
        println!("n={n:>2}: {:.1} ms per pass over all {} weights ({:.2} ns/weight/token)", total * 1e3, elems, total * 1e9 / (elems * n) as f64);
    }
    Ok(())
}
