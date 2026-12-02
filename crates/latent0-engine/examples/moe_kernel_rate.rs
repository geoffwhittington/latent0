//! Single-thread rate of the exact 16-bit share kernel on a MoE-shaped matrix (DeepSeek-V2-Lite
//! dense view: down = 2048 x 92,928), for 1 token (decode) and 32 tokens (prefill).
use std::time::Instant;
fn main() -> anyhow::Result<()> {
    let (rows, cols) = (2048usize, 92_928usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
    let q = latent0_kernel::QMatrix::new_rows16(&w, rows, cols)?;
    let p = latent0_field::P;
    for n in [1usize, 32] {
        let s: Vec<u64> = (0..n * cols).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % p).collect();
        let t = Instant::now();
        let reps = if n == 1 { 5 } else { 1 };
        for _ in 0..reps {
            std::hint::black_box(q.apply(&s, n)?);
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!("tokens {n}: {:.3}s per apply, {:.2} G weight-MAC/s", dt, (rows * cols * n) as f64 / dt / 1e9);
    }
    Ok(())
}
