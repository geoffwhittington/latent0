//! The GPU kernel must be bit-identical to the CPU kernel on every output.
//! Adapter: `LATENT0_GPU_TEST_ADAPTER` (substring, default "llvmpipe", which Mesa provides
//! without GPU device permissions). Fails if the adapter is missing: no silent skip.
use latent0_field::P;
use latent0_gpu::Gpu;
use latent0_kernel::{QMatrix, W16};

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

fn mat(rows: usize, cols: usize, seed: u64, extreme: bool) -> QMatrix {
    let mut r = rng(seed);
    let mut w16: Vec<i16> = (0..rows * cols).map(|_| r() as i16).collect();
    if extreme && rows >= 2 {
        for c in 0..cols {
            w16[c] = i16::MIN;
            w16[cols + c] = i16::MAX;
        }
    }
    QMatrix {
        rows,
        cols,
        frac: 0,
        w: Vec::new(),
        w16: W16::from(w16),
        q4: None,
        row_frac: Some(vec![0; rows]),
        align_delta: None,
        accel: Default::default(),
    }
}

fn adapter() -> String {
    std::env::var("LATENT0_GPU_TEST_ADAPTER").unwrap_or_else(|_| "llvmpipe".into())
}

#[test]
fn gpu_kernel_is_bit_identical_to_cpu() {
    let gpu = Gpu::new(Some(&adapter())).expect("test adapter");
    eprintln!("adapter: {:?}", gpu.info.name);
    let mut r = rng(7);
    for (i, (rows, cols)) in [(1, 1), (5, 3), (17, 64), (9, 65), (33, 576), (7, 1536), (3, 1601), (130, 4864), (2, 32768), (4, 70000)]
        .into_iter()
        .enumerate()
    {
        let m = mat(rows, cols, 100 + i as u64, true);
        for n in [1, 2, 3, 4, 5, 9] {
            // shares: uniform field elements plus the extremes 0 and p-1
            let mut s: Vec<u64> = (0..n * cols).map(|_| r() % P).collect();
            s[0] = P - 1;
            if s.len() > 1 {
                s[1] = 0;
            }
            for c in 0..cols.min(8) {
                s[c] = P - 1;
            }
            let want = m.apply16_cpu(&s, n).unwrap();
            let got = gpu.apply16(&m, &s, n).unwrap();
            assert_eq!(got, want, "rows {rows} cols {cols} n {n}");
        }
    }
}

#[test]
fn gpu_row_chunking_and_reuse_are_exact() {
    let mut gpu = Gpu::new(Some(&adapter())).expect("test adapter");
    gpu.set_max_binding(4096); // force many row chunks
    let m = mat(301, 577, 9, true);
    let mut r = rng(3);
    for n in [1, 4, 7] {
        let s: Vec<u64> = (0..n * 577).map(|_| r() % P).collect();
        assert_eq!(gpu.apply16(&m, &s, n).unwrap(), m.apply16_cpu(&s, n).unwrap());
    }
    // wide rows: many segments summed in 64-bit (Qwen2.5-7B MLP down is 18944 wide)
    let wide = mat(3, 18944, 5, true);
    let s: Vec<u64> = (0..2 * 18944).map(|i| if i % 3 == 0 { P - 1 } else { r() % P }).collect();
    assert_eq!(gpu.apply16(&wide, &s, 2).unwrap(), wide.apply16_cpu(&s, 2).unwrap());
}

#[test]
fn gpu_batched_products_are_exact() {
    let gpu = Gpu::new(Some(&adapter())).expect("test adapter");
    let (a, b, c) = (mat(64, 96, 11, true), mat(130, 96, 12, false), mat(130, 577, 13, true));
    let mut r = rng(5);
    for n in [1, 4, 6] {
        let x1: Vec<u64> = (0..n * 96).map(|_| r() % P).collect();
        let x2: Vec<u64> = (0..n * 577).map(|_| r() % P).collect();
        let got = gpu.apply_many(&[(&a, &x1), (&b, &x1), (&c, &x2)], n).unwrap();
        assert_eq!(got[0], a.apply16_cpu(&x1, n).unwrap());
        assert_eq!(got[1], b.apply16_cpu(&x1, n).unwrap());
        assert_eq!(got[2], c.apply16_cpu(&x2, n).unwrap());
    }
}

#[test]
fn oversized_batches_are_declined_not_crashed() {
    use latent0_kernel::Accel;
    let gpu = Gpu::new(Some(&adapter())).expect("test adapter");
    let m = mat(2, 18944, 21, false);
    // a prefill so long its share buffer exceeds any device binding: the accelerator declines
    // (the caller then runs the CPU kernel) instead of failing or crashing the worker
    let n = 1 << 20;
    assert!(!gpu.fits(&[(&m, &[])], n));
    let dummy = vec![0u64; 0];
    assert!(Accel::apply16_many(&gpu, &[(&m, &dummy)], n).is_none());
    // empty matrices are declined too
    let empty = mat(0, 4, 1, false);
    assert!(!gpu.fits(&[(&empty, &[])], 1));
}
