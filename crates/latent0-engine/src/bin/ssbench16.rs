//! Microbenchmark: 16-bit per-row kernel on 1.7B-sized matrices.
use latent0_engine::ss::{P, QMatrix};
use std::time::Instant;
fn main() -> anyhow::Result<()> {
    for &(r, c) in &[(2048usize, 8192usize), (16384, 2048), (6144, 2048)] {
        let w: Vec<f32> = (0..r * c).map(|i| ((i * 7919) % 1000) as f32 / 700.0 - 0.7).collect();
        let q = QMatrix::new_rows16(&w, r, c)?;
        for n in [1usize, 2, 16, 75] {
            let s: Vec<u64> = (0..n * c).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let _ = q.apply(&s, n)?;
            let t = Instant::now();
            std::hint::black_box(q.apply(&s, n)?);
            let dt = t.elapsed().as_secs_f64();
            println!("{r}x{c} n={n:<3} {:>8.1} ms  {:>6.2} GMAC/s  weights {:.1} GB/s", dt * 1e3, (r * c * n) as f64 / dt / 1e9, (r * c * 2) as f64 / dt / 1e9);
        }
    }
    Ok(())
}
