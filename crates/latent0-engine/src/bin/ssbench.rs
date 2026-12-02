//! Microbenchmark of the secret-sharing party kernel.
use latent0_engine::ss::{P, QMatrix};
use std::time::Instant;
fn main() -> anyhow::Result<()> {
    for &(r, c) in &[(576usize, 576usize), (3072, 576), (576, 1536), (49152, 576)] {
        let w: Vec<f32> = (0..r * c).map(|i| ((i * 7919) % 1000) as f32 / 700.0 - 0.7).collect();
        let q = QMatrix::new(&w, r, c)?;
        for n in [1usize, 2, 8, 64] {
            let s: Vec<u64> = (0..n * c).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let _ = q.apply(&s, n)?;
            let t = Instant::now();
            let reps = if r * c * n > 50_000_000 { 1 } else { 5 };
            for _ in 0..reps {
                std::hint::black_box(q.apply(&s, n)?);
            }
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            println!("{r}x{c} n={n:<3} {:>8.2} ms  {:>6.2} GMAC/s (x3 limbs)", dt * 1e3, (r * c * n) as f64 / dt / 1e9);
        }
    }
    Ok(())
}
