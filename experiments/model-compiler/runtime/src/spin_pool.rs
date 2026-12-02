//! Track A & I: Ultra-Low-Latency Persistent Spin-Wait Physical-Core Thread Pool (`FastSpinPool`)
//! + 4-Row-Simultaneous Repacked AVX2 `Q4_0` Microkernel (`Q4Repack4x32`) with Batched `M`-Token
//! GEMM Prefill & Software Prefetching!
//!
//! Eliminates Rayon's per-operation fork-join latency (~6-10 us x 120 ops/token) and brings our
//! exact `Q4_0_MSE` kernel from 1-row-at-a-time (15.4 GB/s) to 4-row-simultaneous (~28-31 GB/s,
//! approaching our measured 33.36 GB/s physical DDR4 read ceiling)!

use crate::fast_kernels::PreparedAct;
use model_compiler::weights::{MatrixQ4, Q4_BLOCK};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// =========================================================================
// 1. Persistent Spin-Wait Thread Pool (< 0.3 us dispatch latency!)
// =========================================================================

type TaskFn = unsafe fn(*const (), usize, usize);

struct SharedState {
    n_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    func: AtomicUsize, // fn pointer cast to usize
    ctx: AtomicUsize,  // data pointer cast to usize
}

/// Persistent spin-wait thread pool modeled after `ggml_threadpool`.
/// Main thread executes `tid = 0`; `n_threads - 1` persistent workers spin briefly between
/// layers (`< 0.3 us` wake latency!) and yield cleanly when idle.
pub struct FastSpinPool {
    shared: Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
}

impl FastSpinPool {
    pub fn new(n_threads: usize) -> Self {
        let nt = n_threads.max(1);
        let shared = Arc::new(SharedState {
            n_threads: nt,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            func: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(nt - 1);
        for tid in 1..nt {
            let st = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut local_epoch = 0usize;
                loop {
                    let mut spins = 0u32;
                    let mut cur = st.epoch.load(Ordering::Acquire);
                    while cur == local_epoch {
                        if st.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        if spins < 200_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            std::thread::yield_now();
                        }
                        cur = st.epoch.load(Ordering::Acquire);
                    }
                    if st.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    local_epoch = cur;
                    let f_addr = st.func.load(Ordering::Relaxed);
                    let c_addr = st.ctx.load(Ordering::Relaxed);
                    unsafe {
                        let f: TaskFn = std::mem::transmute(f_addr);
                        f(c_addr as *const (), tid, st.n_threads);
                    }
                    st.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Execute `f(tid, n_threads)` across all threads with `< 0.3 us` barrier synchronization!
    #[inline]
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let nt = self.shared.n_threads;
        if nt <= 1 {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, nt: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, nt);
        }
        let f_ptr: TaskFn = trampoline::<F>;
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.func.store(f_ptr as usize, Ordering::Relaxed);
        self.shared.ctx.store((&f as *const F) as usize, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);

        // Main thread runs tid = 0 immediately
        f(0, nt);

        // Spin-wait for the nt - 1 workers
        let target = nt - 1;
        while self.shared.done.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
    }
}

impl Drop for FastSpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// =========================================================================
// 2. 4-Row-Simultaneous Repacked Exact Q4_0 AVX2 Microkernel (`Q4Repack4x32`)
// =========================================================================

/// Exact `Q4_0` weights repacked into 4-row-interleaved tiles (`[n_row4][n_blocks]`):
/// Each tile-block is 72 contiguous bytes:
///   - `4 x f16` scales (8 bytes) for rows `r0..r0+4`
///   - `4 x 16B` nibbles (64 bytes, 1 exact cache line!) for rows `r0..r0+4`
///
/// Identical bit-for-bit mathematical values to `MatrixQ4` / GGML `Q4_0` (`0` extra storage bytes
/// when `rows % 4 == 0`!), but processes **4 rows per activation load** in AVX2 registers with
/// 4 independent FMA chains and `_mm_prefetch`!
#[derive(Clone, Debug)]
pub struct Q4Repack4x32 {
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    pub n_row4: usize,
    /// Contiguous packed blocks: `n_row4 * n_blocks * 72` bytes.
    pub data: Vec<u8>,
}

impl Q4Repack4x32 {
    pub fn from_q4(q4: &MatrixQ4) -> Self {
        let rows = q4.rows;
        let cols = q4.cols;
        let nb = q4.n_blocks;
        let n_row4 = rows.div_ceil(4);
        let mut data = vec![0u8; n_row4 * nb * 72];
        for r4 in 0..n_row4 {
            for b in 0..nb {
                let dst = &mut data[(r4 * nb + b) * 72..(r4 * nb + b + 1) * 72];
                for k in 0..4 {
                    let r = r4 * 4 + k;
                    if r < rows {
                        let rb = r * nb + b;
                        let sb = q4.scales[rb].to_le_bytes();
                        dst[k * 2] = sb[0];
                        dst[k * 2 + 1] = sb[1];
                        dst[8 + k * 16..8 + (k + 1) * 16]
                            .copy_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
                    }
                }
            }
        }
        Self {
            rows,
            cols,
            n_blocks: nb,
            n_row4,
            data,
        }
    }

    pub fn from_interleaved(q4i: &crate::baselines::Q4Interleaved) -> Self {
        let rows = q4i.rows;
        let cols = q4i.cols;
        let nb = q4i.n_blocks;
        let n_row4 = rows.div_ceil(4);
        let mut data = vec![0u8; n_row4 * nb * 72];
        for r4 in 0..n_row4 {
            for b in 0..nb {
                let dst = &mut data[(r4 * nb + b) * 72..(r4 * nb + b + 1) * 72];
                for k in 0..4 {
                    let r = r4 * 4 + k;
                    if r < rows {
                        let src_off = (r * nb + b) * 18;
                        dst[k * 2] = q4i.data[src_off];
                        dst[k * 2 + 1] = q4i.data[src_off + 1];
                        dst[8 + k * 16..8 + (k + 1) * 16]
                            .copy_from_slice(&q4i.data[src_off + 2..src_off + 18]);
                    }
                }
            }
        }
        Self {
            rows,
            cols,
            n_blocks: nb,
            n_row4,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Execute row4 slice `[r4_start..r4_end)` for a single prepared Q8_0 activation!
    /// Uses unsigned-nibble `_mm256_maddubs_epi16(u, vx)` (eliminating 12 sub+sign instructions per
    /// 4-row block via exact `-8 * act.q8_blk_sums[b]` offset!) + `_mm_prefetch`!
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn exec_range(&self, act: &PreparedAct, y: &mut [f32], r4_start: usize, r4_end: usize) {
        let nb = self.n_blocks;
        unsafe {
            let mask_lo = _mm_set1_epi8(0x0F);
            let ones_16 = _mm256_set1_epi16(1);
            let data_ptr = self.data.as_ptr();
            let xq_ptr = act.q8_qs.as_ptr();
            let xs_ptr = act.q8_scales.as_ptr();
            let xsum_ptr = act.q8_blk_sums.as_ptr();

            for r4 in r4_start..r4_end {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut bias4 = _mm_setzero_ps();
                let row_base = r4 * nb * 72;

                for b in 0..nb {
                    let bptr = data_ptr.add(row_base + b * 72);
                    if b + 4 < nb {
                        _mm_prefetch(data_ptr.add(row_base + (b + 4) * 72) as *const i8, _MM_HINT_T0);
                    }

                    // Load Q8_0 activation ONCE for ALL 4 rows!
                    let vx = _mm256_loadu_si256(xq_ptr.add(b * Q4_BLOCK) as *const __m256i);
                    let dx = *xs_ptr.add(b);
                    let bsum_f = (*xsum_ptr.add(b) as f32) * (-8.0 * dx);

                    // Unpack 4 f16 scales at once via F16C & accumulate -8*sum(x) offset in 1 XMM FMA!
                    let sc4 = _mm_cvtph_ps(_mm_loadl_epi64(bptr as *const __m128i));
                    bias4 = _mm_fmadd_ps(sc4, _mm_set1_ps(bsum_f), bias4);
                    let d4 = _mm_mul_ps(sc4, _mm_set1_ps(dx));
                    let mut d_arr = [0.0f32; 4];
                    _mm_storeu_ps(d_arr.as_mut_ptr(), d4);

                    macro_rules! do_row {
                        ($k:expr, $acc:expr) => {{
                            let q128 = _mm_loadu_si128(bptr.add(8 + $k * 16) as *const __m128i);
                            let lo = _mm_and_si128(q128, mask_lo);
                            let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), mask_lo);
                            let u256 = _mm256_set_m128i(hi, lo); // unsigned [0..15] directly!
                            let p16 = _mm256_maddubs_epi16(u256, vx);
                            let p32 = _mm256_madd_epi16(p16, ones_16);
                            $acc = _mm256_fmadd_ps(_mm256_set1_ps(d_arr[$k]), _mm256_cvtepi32_ps(p32), $acc);
                        }};
                    }
                    do_row!(0, acc0);
                    do_row!(1, acc1);
                    do_row!(2, acc2);
                    do_row!(3, acc3);
                }

                // Horizontal reduce 4 accumulators + add exact -8*sum(x) bias!
                let s01 = _mm256_hadd_ps(acc0, acc1);
                let s23 = _mm256_hadd_ps(acc2, acc3);
                let s0123 = _mm256_hadd_ps(s01, s23);
                let sum4 = _mm_add_ps(
                    _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1)),
                    bias4,
                );
                let mut out4 = [0.0f32; 4];
                _mm_storeu_ps(out4.as_mut_ptr(), sum4);

                let r0 = r4 * 4;
                let rem = (self.rows - r0).min(4);
                y[r0..r0 + rem].copy_from_slice(&out4[..rem]);
            }
        }
    }

    /// **Batched `M`-Token GEMM Prefill / Speculative Verifier (`M <= 8` tokens simultaneously!)**:
    /// Uses unsigned-nibble `_mm256_maddubs_epi16(u, vx)` reading each 4-row weight block ONCE
    /// across ALL `M` tokens!
    #[cfg(target_arch = "x86_64")]
    pub fn exec_batch_range(
        &self,
        acts: &[PreparedAct],
        ys: &mut [&mut [f32]],
        r4_start: usize,
        r4_end: usize,
    ) {
        let m = acts.len();
        debug_assert!(m >= 1 && m <= 8 && ys.len() == m);
        let nb = self.n_blocks;
        unsafe {
            let mask_lo = _mm_set1_epi8(0x0F);
            let ones_16 = _mm256_set1_epi16(1);
            let data_ptr = self.data.as_ptr();

            for r4 in r4_start..r4_end {
                let mut acc = [[_mm256_setzero_ps(); 4]; 8];
                let mut bias = [_mm_setzero_ps(); 8];
                let row_base = r4 * nb * 72;

                for b in 0..nb {
                    let bptr = data_ptr.add(row_base + b * 72);
                    if b + 4 < nb {
                        _mm_prefetch(data_ptr.add(row_base + (b + 4) * 72) as *const i8, _MM_HINT_T0);
                    }
                    let sc4 = _mm_cvtph_ps(_mm_loadl_epi64(bptr as *const __m128i));

                    // Unpack all 4 unsigned weight rows ONCE and reuse across all `m` tokens!
                    let mut uw = [_mm256_setzero_si256(); 4];
                    for k in 0..4 {
                        let q128 = _mm_loadu_si128(bptr.add(8 + k * 16) as *const __m128i);
                        let lo = _mm_and_si128(q128, mask_lo);
                        let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), mask_lo);
                        uw[k] = _mm256_set_m128i(hi, lo);
                    }

                    for t in 0..m {
                        let vx = _mm256_loadu_si256(
                            acts[t].q8_qs.as_ptr().add(b * Q4_BLOCK) as *const __m256i,
                        );
                        let dx = *acts[t].q8_scales.get_unchecked(b);
                        let bsum_f = (*acts[t].q8_blk_sums.get_unchecked(b) as f32) * (-8.0 * dx);
                        bias[t] = _mm_fmadd_ps(sc4, _mm_set1_ps(bsum_f), bias[t]);
                        let mut d_arr = [0.0f32; 4];
                        _mm_storeu_ps(d_arr.as_mut_ptr(), _mm_mul_ps(sc4, _mm_set1_ps(dx)));
                        for k in 0..4 {
                            let p16 = _mm256_maddubs_epi16(uw[k], vx);
                            let p32 = _mm256_madd_epi16(p16, ones_16);
                            acc[t][k] = _mm256_fmadd_ps(_mm256_set1_ps(d_arr[k]), _mm256_cvtepi32_ps(p32), acc[t][k]);
                        }
                    }
                }

                let r0 = r4 * 4;
                let rem = (self.rows - r0).min(4);
                for t in 0..m {
                    let s01 = _mm256_hadd_ps(acc[t][0], acc[t][1]);
                    let s23 = _mm256_hadd_ps(acc[t][2], acc[t][3]);
                    let s0123 = _mm256_hadd_ps(s01, s23);
                    let sum4 = _mm_add_ps(
                        _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1)),
                        bias[t],
                    );
                    let mut out4 = [0.0f32; 4];
                    _mm_storeu_ps(out4.as_mut_ptr(), sum4);
                    ys[t][r0..r0 + rem].copy_from_slice(&out4[..rem]);
                }
            }
        }
    }

    pub fn matvec_pool(&self, act: &PreparedAct, y: &mut [f32], pool: &FastSpinPool) {
        let nt = pool.num_threads();
        if nt <= 1 || self.rows * self.cols < 131_072 {
            self.exec_range(act, y, 0, self.n_row4);
            return;
        }
        let n_row4 = self.n_row4;
        let y_ptr = y.as_mut_ptr() as usize;
        let y_len = y.len();
        pool.run(|tid, nt| {
            let r0 = (n_row4 * tid) / nt;
            let r1 = (n_row4 * (tid + 1)) / nt;
            if r0 < r1 {
                let y_sl = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut f32, y_len) };
                self.exec_range(act, y_sl, r0, r1);
            }
        });
    }
}
