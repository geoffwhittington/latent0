//! Bench the exact GPU kernel against the CPU kernel on model-shaped matrices.
//! usage: gpu_bench [adapter-substring] ; env THREADS for the CPU pool.
use latent0_field::P;
use latent0_gpu::Gpu;
use latent0_kernel::{QMatrix, W16};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    for a in latent0_gpu::list_adapters() {
        eprintln!("adapter: {} ({:?}, {:?})", a.name, a.backend, a.device_type);
    }
    let sel = std::env::args().nth(1);
    let gpu = Gpu::new(sel.as_deref())?;
    println!("{{\"adapter\":\"{}\",\"backend\":\"{:?}\",\"cpu_threads\":{},\"rows\":[", gpu.info.name, gpu.info.backend, rayon_threads());
    // (label, rows, cols): SmolLM2-135M qkv/o/gate+up/down and Qwen2.5-0.5B/1.5B MLP shapes
    let shapes = [
        ("135m.qkv", 960, 576),
        ("135m.gu", 3072, 576),
        ("135m.down", 576, 1536),
        ("q05.gu", 9728, 896),
        ("q05.down", 896, 4864),
        ("q15.gu", 17920, 1536),
        ("q15.down", 1536, 8960),
    ];
    let mut first = true;
    for (label, rows, cols) in shapes {
        let mut x = 0x1234_5678u64 ^ rows as u64;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let w16: Vec<i16> = (0..rows * cols).map(|_| r() as i16).collect();
        let m = QMatrix { rows, cols, frac: 0, w: Vec::new(), w16: W16::from(w16), q4: None, row_frac: Some(vec![0; rows]), align_delta: None, accel: Default::default() };
        for n in [1usize, 4, 16, 64] {
            let s: Vec<u64> = (0..n * cols).map(|_| r() % P).collect();
            let want = m.apply16_cpu(&s, n)?;
            let got = gpu.apply16(&m, &s, n)?; // also uploads
            anyhow::ensure!(got == want, "{label} n={n}: GPU result differs from CPU");
            let reps = 5;
            let med = |f: &mut dyn FnMut()| {
                let mut v: Vec<f64> = (0..reps).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[reps / 2]
            };
            let g = med(&mut || { gpu.apply16(&m, &s, n).unwrap(); });
            let c = med(&mut || { m.apply16_cpu(&s, n).unwrap(); });
            let gws = (rows * cols * n) as f64 / g / 1e9;
            println!("{}{{\"shape\":\"{label}\",\"rows\":{rows},\"cols\":{cols},\"n\":{n},\"gpu_ms\":{:.3},\"cpu_ms\":{:.3},\"gpu_gwt_s\":{gws:.2},\"cpu_gwt_s\":{:.2},\"exact\":true}}", if first { "" } else { "," }, g * 1e3, c * 1e3, (rows * cols * n) as f64 / c / 1e9);
            first = false;
        }
    }
    println!("]}}");
    Ok(())
}

fn rayon_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}
