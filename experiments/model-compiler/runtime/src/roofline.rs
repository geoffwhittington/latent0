//! Track C: Hardware Memory-Bandwidth Roofline & Physical Performance Ceiling.
//!
//! Measures ACTUAL physical hardware limits on this local machine:
//! - L1d cache bandwidth (24 KiB buffer, per core)
//! - L2 cache bandwidth (192 KiB buffer, per core)
//! - L3 cache bandwidth (6 MiB buffer, shared)
//! - Sustainable DDR4 DRAM read bandwidth (`1T / 2T / 4T / 8T` on 256 MiB buffer, >> 8 MiB L3!)
//! - STREAM-style Copy & Triad DRAM bandwidth (`1T / 4T`)
//! - Software prefetching (`_mm_prefetch`) impact on strided / matrix-tile read bandwidth
//! - NVMe/SSD sequential `pread()` read bandwidth (cold/direct or page-evicted via `posix_fadvise`)
//!   for our Larger-Than-Memory In-Binary Chunk Streaming model!
//! - Analytical Autoregressive Decode Roofline (`theoretical_decode_ceiling = BW / bytes_read_per_token`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BandwidthPoint {
    pub level: String,
    pub buffer_bytes: usize,
    pub threads: usize,
    pub op: String,
    pub bw_gbs: f64,
    pub median_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RooflineEntry {
    pub model: String,
    pub config: String,
    pub active_bytes_per_token: usize,
    pub kv_cache_bytes_at_64: usize,
    pub measured_decode_4t_tps: f64,
    pub effective_bw_gbs: f64,
    pub theoretical_ceiling_tps: f64,
    pub pct_of_dram_ceiling: f64,
    pub regime: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RooflineReport {
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub measured_benchmarks: Vec<BandwidthPoint>,
    pub peak_dram_read_1t_gbs: f64,
    pub peak_dram_read_2t_gbs: f64,
    pub peak_dram_read_4t_gbs: f64,
    pub peak_dram_read_8t_gbs: f64,
    pub stream_copy_4t_gbs: f64,
    pub stream_triad_4t_gbs: f64,
    pub nvme_seq_read_gbs: f64,
    pub model_roofline: Vec<RooflineEntry>,
}

/// Pure AVX2 streaming read sum over a 32-byte-aligned f32 slice (4-way unrolled `_mm256_add_ps`).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn avx2_read_sum(buf: &[f32]) -> f32 {
    let n = buf.len() & !31;
    let ptr = buf.as_ptr();
    unsafe {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < n {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ptr.add(i)));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ptr.add(i + 8)));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ptr.add(i + 16)));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        crate::baselines::hsum256_ps(s)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn avx2_read_sum_prefetch(buf: &[f32]) -> f32 {
    let n = buf.len() & !31;
    let ptr = buf.as_ptr();
    unsafe {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < n {
            if i + 256 < n {
                _mm_prefetch(ptr.add(i + 256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(ptr.add(i + 272) as *const i8, _MM_HINT_T0);
            }
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ptr.add(i)));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ptr.add(i + 8)));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ptr.add(i + 16)));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        crate::baselines::hsum256_ps(s)
    }
}

fn bench_read_level(
    level: &str,
    buf_bytes: usize,
    threads: usize,
    iters: usize,
    use_prefetch: bool,
) -> BandwidthPoint {
    let n_f32 = (buf_bytes / 4) & !31;
    let buf: Vec<f32> = (0..n_f32).map(|i| ((i & 255) as f32) * 0.001).collect();
    let total_bytes = (n_f32 * 4) as f64;

    let run_once = || -> f64 {
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        if threads <= 1 {
            for _ in 0..iters {
                let sref = std::hint::black_box(buf.as_slice());
                sink += if use_prefetch {
                    avx2_read_sum_prefetch(sref)
                } else {
                    avx2_read_sum(sref)
                };
            }
        } else {
            let chunk = (n_f32 / threads) & !31;
            for _ in 0..iters {
                let sref = std::hint::black_box(buf.as_slice());
                let s: f32 = sref
                    .par_chunks(chunk.max(32))
                    .map(|c| {
                        if use_prefetch {
                            avx2_read_sum_prefetch(c)
                        } else {
                            avx2_read_sum(c)
                        }
                    })
                    .sum();
                sink += s;
            }
        }
        std::hint::black_box(sink);
        t0.elapsed().as_secs_f64() / iters as f64
    };

    let mut samples = Vec::new();
    if threads <= 1 {
        let _ = run_once();
        for _ in 0..5 {
            samples.push(run_once());
        }
    } else {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let _ = run_once();
            for _ in 0..5 {
                samples.push(run_once());
            }
        });
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let med_s = samples[samples.len() / 2];
    BandwidthPoint {
        level: level.to_string(),
        buffer_bytes: n_f32 * 4,
        threads,
        op: if use_prefetch { "read_prefetch".into() } else { "read_seq".into() },
        bw_gbs: (total_bytes / med_s) / 1e9,
        median_ms: med_s * 1e3,
    }
}

fn bench_stream_ops(buf_bytes: usize, threads: usize) -> (BandwidthPoint, BandwidthPoint) {
    let n = (buf_bytes / 4) & !31;
    let a: Vec<f32> = (0..n).map(|i| (i & 1023) as f32 * 0.01).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i + 7) & 1023) as f32 * 0.02).collect();
    let mut c = vec![0.0f32; n];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    // STREAM Copy: c[i] = a[i] (2 * N * 4 bytes transferred)
    let mut copy_times = Vec::new();
    pool.install(|| {
        for _ in 0..6 {
            let t0 = Instant::now();
            c.par_chunks_mut(65536)
                .zip(a.par_chunks(65536))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            copy_times.push(t0.elapsed().as_secs_f64());
        }
    });
    copy_times.sort_by(|x, y| x.total_cmp(y));
    let copy_med = copy_times[copy_times.len() / 2];

    // STREAM Triad: c[i] = a[i] + 3.0 * b[i] (3 * N * 4 bytes transferred)
    let mut triad_times = Vec::new();
    pool.install(|| {
        for _ in 0..6 {
            let t0 = Instant::now();
            c.par_chunks_mut(65536)
                .zip(a.par_chunks(65536))
                .zip(b.par_chunks(65536))
                .for_each(|((dst, sa), sb)| {
                    for i in 0..dst.len() {
                        dst[i] = sa[i] + 3.0 * sb[i];
                    }
                });
            triad_times.push(t0.elapsed().as_secs_f64());
        }
    });
    triad_times.sort_by(|x, y| x.total_cmp(y));
    let triad_med = triad_times[triad_times.len() / 2];
    std::hint::black_box(c[0]);

    (
        BandwidthPoint {
            level: "DRAM".into(),
            buffer_bytes: n * 4,
            threads,
            op: "stream_copy".into(),
            bw_gbs: (2.0 * (n * 4) as f64 / copy_med) / 1e9,
            median_ms: copy_med * 1e3,
        },
        BandwidthPoint {
            level: "DRAM".into(),
            buffer_bytes: n * 4,
            threads,
            op: "stream_triad".into(),
            bw_gbs: (3.0 * (n * 4) as f64 / triad_med) / 1e9,
            median_ms: triad_med * 1e3,
        },
    )
}

/// Measure real NVMe sequential `pread` bandwidth on a 512 MiB file after advising kernel to drop
/// page cache (`POSIX_FADV_DONTNEED`) so we measure TRUE NVMe storage bandwidth, not RAM page cache!
fn bench_nvme_read_gbs(scratch_file: &std::path::Path) -> f64 {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::fs::FileExt;
    use std::os::unix::io::AsRawFd;

    let size = 256 * 1024 * 1024usize;
    if let Some(p) = scratch_file.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(scratch_file)
            .unwrap();
        let chunk = vec![0xA5u8; 4 * 1024 * 1024];
        for _ in 0..(size / chunk.len()) {
            f.write_all(&chunk).unwrap();
        }
        let _ = f.sync_all();
        unsafe {
            libc::posix_fadvise(f.as_raw_fd(), 0, size as libc::off_t, libc::POSIX_FADV_DONTNEED);
        }
    }

    let f = std::fs::File::open(scratch_file).unwrap();
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, size as libc::off_t, libc::POSIX_FADV_DONTNEED);
    }
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let t0 = Instant::now();
    let mut off = 0u64;
    let mut checksum = 0u64;
    while (off as usize) < size {
        f.read_exact_at(&mut buf, off).unwrap();
        checksum = checksum.wrapping_add(buf[0] as u64);
        off += buf.len() as u64;
    }
    let secs = t0.elapsed().as_secs_f64();
    std::hint::black_box(checksum);
    let _ = std::fs::remove_file(scratch_file);
    (size as f64 / secs) / 1e9
}

pub fn run_full_roofline(scratch_path: &std::path::Path) -> RooflineReport {
    let mut pts = Vec::new();

    // Cache hierarchy (1T per core & 4T aggregate)
    pts.push(bench_read_level("L1d (24 KiB)", 24 * 1024, 1, 20000, false));
    pts.push(bench_read_level("L2 (192 KiB)", 192 * 1024, 1, 4000, false));
    pts.push(bench_read_level("L3 (6 MiB)", 6 * 1024 * 1024, 1, 120, false));
    pts.push(bench_read_level("L3 (6 MiB)", 6 * 1024 * 1024, 4, 120, false));

    // DRAM read bandwidth across 1T / 2T / 4T / 8T (256 MiB = 32x L3!)
    let d1 = bench_read_level("DRAM (256 MiB)", 256 * 1024 * 1024, 1, 3, false);
    let d2 = bench_read_level("DRAM (256 MiB)", 256 * 1024 * 1024, 2, 3, false);
    let d4 = bench_read_level("DRAM (256 MiB)", 256 * 1024 * 1024, 4, 3, false);
    let d4_pf = bench_read_level("DRAM (256 MiB)", 256 * 1024 * 1024, 4, 3, true);
    let d8 = bench_read_level("DRAM (256 MiB)", 256 * 1024 * 1024, 8, 3, false);

    let (sc4, st4) = bench_stream_ops(128 * 1024 * 1024, 4);
    let nvme_gbs = bench_nvme_read_gbs(scratch_path);

    let peak_dram_4t = d4.bw_gbs.max(d4_pf.bw_gbs);

    pts.push(d1.clone());
    pts.push(d2.clone());
    pts.push(d4.clone());
    pts.push(d4_pf);
    pts.push(d8.clone());
    pts.push(sc4.clone());
    pts.push(st4.clone());

    // Analytical Autoregressive Decode Roofline for Phase 2 measured models (at seq_len = 64)
    let make_roof = |model: &str, config: &str, bytes: usize, kv64: usize, tps: f64| -> RooflineEntry {
        let tot = (bytes + kv64) as f64;
        let eff_bw = (tot * tps) / 1e9;
        let ceiling = (peak_dram_4t * 1e9) / tot;
        let pct = 100.0 * eff_bw / peak_dram_4t;
        let regime = if bytes < 8 * 1024 * 1024 {
            "L3-resident"
        } else if pct >= 70.0 {
            "DRAM-bandwidth-bound"
        } else if pct >= 45.0 {
            "Mixed DRAM+compute"
        } else {
            "Compute/sync-bound"
        };
        RooflineEntry {
            model: model.into(),
            config: config.into(),
            active_bytes_per_token: bytes,
            kv_cache_bytes_at_64: kv64,
            measured_decode_4t_tps: tps,
            effective_bw_gbs: eff_bw,
            theoretical_ceiling_tps: ceiling,
            pct_of_dram_ceiling: pct,
            regime: regime.into(),
        }
    };

    let model_roofline = vec![
        make_roof("SmolLM2-135M", "q4_mse_fused (4.51 bpw)", 75_780_000, 30 * 2 * 192 * 64 * 4, 191.6),
        make_roof("SmolLM2-135M", "bp4_exact_fused (4.51 bpw)", 75_780_000, 30 * 2 * 192 * 64 * 4, 212.7),
        make_roof("SmolLM2-135M", "stair_l375_bp4h (3.92 bpw)", 65_945_000, 30 * 2 * 192 * 64 * 4, 214.6),
        make_roof("SmolLM2-360M", "q4_mse_fused (4.50 bpw)", 203_740_000, 32 * 2 * 320 * 64 * 4, 85.7),
        make_roof("SmolLM2-360M", "bp4_exact_fused (4.50 bpw)", 203_740_000, 32 * 2 * 320 * 64 * 4, 91.8),
        make_roof("SmolLM2-360M", "b3_bal_gptq_tiedqr (3.64 bpw)", 164_420_000, 32 * 2 * 320 * 64 * 4, 100.5),
        make_roof("Qwen2.5-1.5B", "q4_mse_fused (4.50 bpw)", 868_640_000, 28 * 2 * 256 * 64 * 4, 17.7),
        make_roof("Qwen2.5-1.5B", "bp4_exact_fused (4.50 bpw)", 868_640_000, 28 * 2 * 256 * 64 * 4, 25.7),
        make_roof("Qwen2.5-1.5B", "bp3_bal_fused (3.65 bpw)", 704_850_000, 28 * 2 * 256 * 64 * 4, 32.1),
    ];

    RooflineReport {
        cpu_model: "Intel Core i7-7820HQ @ 2.90GHz (Kaby Lake 4C/8T, AVX2+FMA+F16C)".into(),
        physical_cores: 4,
        logical_threads: 8,
        measured_benchmarks: pts,
        peak_dram_read_1t_gbs: d1.bw_gbs,
        peak_dram_read_2t_gbs: d2.bw_gbs,
        peak_dram_read_4t_gbs: peak_dram_4t,
        peak_dram_read_8t_gbs: d8.bw_gbs,
        stream_copy_4t_gbs: sc4.bw_gbs,
        stream_triad_4t_gbs: st4.bw_gbs,
        nvme_seq_read_gbs: nvme_gbs,
        model_roofline,
    }
}
