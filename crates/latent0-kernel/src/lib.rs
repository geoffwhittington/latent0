//! Quantized matrix representation and exact share-multiplication kernels.
//!
//! This crate contains no model loader or process orchestration. It evaluates public
//! quantized matrices on secret shares using exact limb arithmetic.
//!
//! On `wasm32`, enable `wasm-simd128` together with `-C target-feature=+simd128` to use
//! two-lane SIMD for the 32-bit weight dot products. The default build retains the scalar
//! implementation; both paths preserve exact integer-valued `f64` accumulation bounds.

use anyhow::{Result, ensure};
use latent0_field::{P, add, mul, reduce_i128};

pub mod q4;
pub mod ring32;
pub use q4::{Q4_GROUP_SIZE, Q4_MAX_SCALE, Q4Matrix, Q4Storage};
pub use ring32::{apply_matrix_ring32, apply_regions16_ring32, apply_regions16_ring64};

/// Weights are quantised to |W_q| < 2^wbits(). wbits adapts to the widest matrix so that
/// 2^wbits · 2^21 (limb) · cols < 2^53 keeps the f64 limb arithmetic exact (20 for SmolLM2-135M/360M,
/// 19 for 1.7B whose MLP is 8192 wide).
/// Weights quantised to |W_q| < 2^20 (stored as i32).
pub const WBITS: i32 = 20;
static WBITS_DYN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(WBITS);

pub fn wbits() -> i32 {
    WBITS_DYN.load(std::sync::atomic::Ordering::SeqCst)
}

/// Largest weight bit-width that keeps every partial sum exact for `maxcols` columns.
pub fn set_wbits_for_cols(maxcols: usize) {
    let w = ((1u64 << 32) as f64 / maxcols as f64).log2().floor() as i32;
    WBITS_DYN.store(w.min(WBITS), std::sync::atomic::Ordering::SeqCst);
}

/// Weight scale exponent for a matrix: max|W| * 2^fw <= 2^WBITS.
pub fn weight_frac(w: &[f32]) -> i32 {
    let m = w.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-6) as f64;
    // largest frac with max|W|·2^frac <= 2^WBITS - 1
    let mut f = wbits() - m.log2().ceil() as i32;
    let lim = (1u64 << wbits()) as f64 - 1.0;
    while m * 2f64.powi(f + 1) <= lim {
        f += 1;
    }
    while m * 2f64.powi(f) > lim {
        f -= 1;
    }
    f
}

/// Storage of 16-bit weights: owned, or borrowed from shared read-only bytes (for example a
/// memory-mapped, digest-verified shard file). Weights are public, so several party
/// processes on one host may map the same pages: one copy of the kernel in RAM instead of
/// one per party. Little-endian i16 layout; alignment is checked at construction.
pub enum W16 {
    Owned(Vec<i16>),
    /// `owner` keeps the bytes alive; `ptr`/`len` were validated once at construction.
    Shared { owner: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>, ptr: *const i16, len: usize },
    /// Cache-line prepacked 4-row × 8-column panels: `[rb][cb][4 rows × 8 cols = 64 bytes]`.
    /// Turns 4 strided row streams into 1 sequential 64-byte cache-line stream with zero extra RAM.
    Packed4x8(Vec<i16>),
}

// SAFETY: `Shared` points into immutable bytes kept alive by `owner` (the `shared` contract);
// sharing read-only i16 data between threads is safe.
unsafe impl Send for W16 {}
unsafe impl Sync for W16 {}

impl W16 {
    /// Borrow `len` i16 values at byte `offset` of `bytes` (copies instead when unaligned or on
    /// a big-endian target).
    ///
    /// # Safety
    /// `bytes.as_ref()` must return the same, immutable memory for as long as any clone of the
    /// `Arc` lives (true for `Vec<u8>` and for a read-only `memmap2::Mmap` of a file that is
    /// never modified in place).
    pub unsafe fn shared(bytes: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>, offset: usize, len: usize) -> Result<Self> {
        let b = (*bytes).as_ref();
        let n = len.checked_mul(2).context_overflow()?;
        ensure!(offset.checked_add(n).is_some_and(|e| e <= b.len()), "W16 range out of bounds");
        let ptr = b[offset..].as_ptr();
        if cfg!(target_endian = "little") && (ptr as usize) % std::mem::align_of::<i16>() == 0 {
            Ok(W16::Shared { ptr: ptr as *const i16, owner: bytes, len })
        } else {
            Ok(W16::Owned(b[offset..offset + n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()))
        }
    }
    pub fn is_shared(&self) -> bool {
        matches!(self, W16::Shared { .. })
    }
    pub fn is_packed4x8(&self) -> bool {
        matches!(self, W16::Packed4x8(_))
    }
    pub fn packed4x8_slice(&self) -> Option<&[i16]> {
        match self {
            W16::Packed4x8(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

trait OverflowCtx<T> {
    fn context_overflow(self) -> Result<T>;
}
impl<T> OverflowCtx<T> for Option<T> {
    fn context_overflow(self) -> Result<T> {
        self.ok_or_else(|| anyhow::anyhow!("W16 length overflows"))
    }
}

impl Default for W16 {
    fn default() -> Self {
        W16::Owned(Vec::new())
    }
}

impl From<Vec<i16>> for W16 {
    fn from(v: Vec<i16>) -> Self {
        W16::Owned(v)
    }
}

impl std::ops::Deref for W16 {
    type Target = [i16];
    fn deref(&self) -> &[i16] {
        match self {
            W16::Owned(v) | W16::Packed4x8(v) => v,
            W16::Shared { ptr, len, owner: _ } => {
                // SAFETY: bounds, alignment and endianness were checked once in `W16::shared`, and
                // its contract guarantees the bytes (kept alive by `owner`) never change or move.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
        }
    }
}

impl std::ops::DerefMut for W16 {
    /// Mutation (test-only attack modes) copies shared weights into an owned buffer first.
    fn deref_mut(&mut self) -> &mut [i16] {
        if let W16::Shared { .. } = self {
            *self = W16::Owned(self.to_vec());
        }
        match self {
            W16::Owned(v) | W16::Packed4x8(v) => v,
            W16::Shared { .. } => unreachable!(),
        }
    }
}

/// Party-side quantised public matrix.
pub struct QMatrix {
    pub rows: usize,
    pub cols: usize,
    /// global weight scale (i32 storage); for i16 storage = min of the row scales
    pub frac: i32,
    /// [rows, cols] i32 — |W_q| < 2^wbits (empty when `w16` is used)
    pub w: Vec<i32>,
    /// [rows, cols] i16 with a scale PER ROW — half the memory traffic (unfused protocol)
    pub w16: W16,
    /// Optional native packed INT4 grouped weights (`q4_g128`, exact over F_P, 3.88x smaller than i16)
    pub q4: Option<q4::Q4Matrix>,
    pub row_frac: Option<Vec<i32>>,
    /// fused cross-term matrices: row_frac[r] = partner_row_frac[r] + align_delta
    pub align_delta: Option<i32>,
    /// Device-side copy of the weights, owned by an installed [`Accel`] backend. Lives and dies
    /// with this matrix, so a GPU never computes with weights of a dropped (evicted) matrix.
    pub accel: AccelSlot,
}

impl QMatrix {
    /// Compute `N` independent Freivalds projections `v_k = r_k^T · W mod P` in ONE L1-blocked,
    /// multi-core pass over this matrix. Adaptive column block sizing (`(2048 / N).clamp(32, 256)`)
    /// keeps the accumulator working set `<= 32 KiB` per core even at `N = 16..=32` sets.
    pub fn rt_mul_batch(&self, rs: &[&[u64]]) -> Vec<Vec<u64>> {
        if let Some(ref q4m) = self.q4 {
            return q4m.rt_mul_batch(rs);
        }
        use rayon::prelude::*;
        let nsets = rs.len();
        if nsets == 0 {
            return Vec::new();
        }
        for r in rs {
            assert_eq!(r.len(), self.rows);
        }
        let cols = self.cols;
        let rows = self.rows;
        let block = (2048 / nsets).clamp(32, 256);
        let nblocks = cols.div_ceil(block);
        let use_w16 = self.row_frac.is_some();

        let block_results: Vec<(usize, Vec<u64>)> = (0..nblocks)
            .into_par_iter()
            .map(|bi| {
                let c0 = bi * block;
                let c1 = (c0 + block).min(cols);
                let blen = c1 - c0;
                let mut acc = vec![0i128; nsets * blen];
                if use_w16 {
                    if let Some(p) = self.w16.packed4x8_slice() {
                        let cb_total = cols / 8;
                        let full_rows = (rows / 4) * 4;
                        for rb in 0..(rows / 4) {
                            let r_base = rb * 4;
                            for c in c0..c1 {
                                let cb = c / 8;
                                let ci = c % 8;
                                let panel = &p[(rb * cb_total + cb) * 32..];
                                let col_off = c - c0;
                                for rr in 0..4 {
                                    let w = panel[rr * 8 + ci] as i128;
                                    for s in 0..nsets {
                                        acc[s * blen + col_off] += (rs[s][r_base + rr] as i128) * w;
                                    }
                                }
                            }
                        }
                        for i in full_rows..rows {
                            let row = &p[i * cols + c0..i * cols + c1];
                            for s in 0..nsets {
                                let ri = rs[s][i] as i128;
                                let a_slice = &mut acc[s * blen..(s + 1) * blen];
                                for (a, &w) in a_slice.iter_mut().zip(row) {
                                    *a += ri * (w as i128);
                                }
                            }
                        }
                    } else {
                        let w16 = &self.w16;
                        for i in 0..rows {
                            let row = &w16[i * cols + c0..i * cols + c1];
                            for s in 0..nsets {
                                let ri = rs[s][i] as i128;
                                let a_slice = &mut acc[s * blen..(s + 1) * blen];
                                for (a, &w) in a_slice.iter_mut().zip(row) {
                                    *a += ri * (w as i128);
                                }
                            }
                        }
                    }
                } else {
                    let w32 = &self.w;
                    for i in 0..rows {
                        let row = &w32[i * cols + c0..i * cols + c1];
                        for s in 0..nsets {
                            let ri = rs[s][i] as i128;
                            let a_slice = &mut acc[s * blen..(s + 1) * blen];
                            for (a, &w) in a_slice.iter_mut().zip(row) {
                                *a += ri * (w as i128);
                            }
                        }
                    }
                }
                let reduced: Vec<u64> = acc.into_iter().map(reduce_i128).collect();
                (c0, reduced)
            })
            .collect();

        let mut out = vec![vec![0u64; cols]; nsets];
        for (c0, reduced) in block_results {
            let blen = (cols - c0).min(block);
            for s in 0..nsets {
                out[s][c0..c0 + blen].copy_from_slice(&reduced[s * blen..(s + 1) * blen]);
            }
        }
        out
    }

    /// Exact weight value at `(r, c)` for any `QMatrix` layout (`q4_g32`, `i16` row-major /
    /// `Packed4x8`, or `i32`).
    #[inline]
    pub fn weight_at(&self, r: usize, c: usize) -> i64 {
        if let Some(ref q4m) = self.q4 {
            return q4m.get(r, c);
        }
        if self.row_frac.is_some() {
            if let Some(p) = self.w16.packed4x8_slice() {
                let full_rows = (self.rows / 4) * 4;
                if r < full_rows {
                    let cb_total = self.cols / 8;
                    let rb = r / 4;
                    let rr = r % 4;
                    let cb = c / 8;
                    let ci = c % 8;
                    if cb < cb_total {
                        return p[(rb * cb_total + cb) * 32 + rr * 8 + ci] as i64;
                    }
                    // tail cols when cols % 8 != 0 are stored at the end? Note pack4x8 requires cols % 8 == 0
                }
                return p[r * self.cols + c] as i64;
            }
            return self.w16[r * self.cols + c] as i64;
        }
        self.w[r * self.cols + c] as i64
    }

    /// Compute per-group Freivalds projections `v_{s, g} = sum_{r in group_ranges[g]} r_s[r] * W[r, :] mod P`
    /// across all `group_ranges` (e.g., all `E` MoE experts + optional shared block) in ONE pass,
    /// returning `[group][set][cols]`. Works identically for `q4_g32`, `i16`, and `i32`.
    pub fn rt_mul_batch_row_groups(&self, rs: &[&[u64]], group_ranges: &[Vec<[usize; 2]>]) -> Vec<Vec<Vec<u64>>> {
        if let Some(ref q4m) = self.q4 {
            return q4m.rt_mul_batch_row_groups(rs, group_ranges);
        }
        use rayon::prelude::*;
        let nsets = rs.len();
        if nsets == 0 || group_ranges.is_empty() {
            return vec![vec![vec![0u64; self.cols]; nsets]; group_ranges.len()];
        }
        for r in rs {
            assert_eq!(r.len(), self.rows);
        }
        let cols = self.cols;
        let use_w16 = self.row_frac.is_some();
        group_ranges
            .par_iter()
            .map(|ranges| {
                let mut acc = vec![0i128; nsets * cols];
                if use_w16 {
                    if let Some(p) = self.w16.packed4x8_slice() {
                        let cb_total = cols / 8;
                        let full_rows = (self.rows / 4) * 4;
                        for &[ra, rb_end] in ranges {
                            for i in ra..rb_end.min(self.rows) {
                                if i < full_rows {
                                    let rb = i / 4;
                                    let rr = i % 4;
                                    for cb in 0..cb_total {
                                        let panel = &p[(rb * cb_total + cb) * 32 + rr * 8..];
                                        let c0 = cb * 8;
                                        for s in 0..nsets {
                                            let ri = rs[s][i] as i128;
                                            let dst = &mut acc[s * cols + c0..s * cols + c0 + 8];
                                            for k in 0..8 {
                                                dst[k] += ri * (panel[k] as i128);
                                            }
                                        }
                                    }
                                } else {
                                    let row = &p[i * cols..(i + 1) * cols];
                                    for s in 0..nsets {
                                        let ri = rs[s][i] as i128;
                                        let dst = &mut acc[s * cols..(s + 1) * cols];
                                        for (a, &w) in dst.iter_mut().zip(row) {
                                            *a += ri * (w as i128);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let w16 = &self.w16;
                        for &[ra, rb_end] in ranges {
                            for i in ra..rb_end.min(self.rows) {
                                let row = &w16[i * cols..(i + 1) * cols];
                                for s in 0..nsets {
                                    let ri = rs[s][i] as i128;
                                    let dst = &mut acc[s * cols..(s + 1) * cols];
                                    for (a, &w) in dst.iter_mut().zip(row) {
                                        *a += ri * (w as i128);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let w32 = &self.w;
                    for &[ra, rb_end] in ranges {
                        for i in ra..rb_end.min(self.rows) {
                            let row = &w32[i * cols..(i + 1) * cols];
                            for s in 0..nsets {
                                let ri = rs[s][i] as i128;
                                let dst = &mut acc[s * cols..(s + 1) * cols];
                                for (a, &w) in dst.iter_mut().zip(row) {
                                    *a += ri * (w as i128);
                                }
                            }
                        }
                    }
                }
                (0..nsets)
                    .map(|s| {
                        acc[s * cols..(s + 1) * cols]
                            .iter()
                            .map(|&v| reduce_i128(v))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }
}

/// Opaque per-matrix storage for an accelerator backend (e.g. uploaded GPU buffers).
#[derive(Default)]
pub struct AccelSlot(pub std::sync::OnceLock<Box<dyn std::any::Any + Send + Sync>>);

/// An optional exact accelerator for the 16-bit per-row kernel (e.g. `latent0-gpu`).
///
/// Contract: `apply16` returns exactly `W·s mod p` (bit-identical to the CPU kernel) or
/// `None` to decline (the CPU kernel then runs). Results are additionally Freivalds-checked
/// by the client like any other party output, so a faulty device cannot pass silently.
pub trait Accel: Send + Sync {
    fn name(&self) -> &str {
        "gpu"
    }
    fn apply16(&self, m: &QMatrix, s: &[u64], n: usize) -> Option<Result<Vec<u64>>>;
    /// Several products with the same token count in one device round trip.
    fn apply16_many(&self, _jobs: &[(&QMatrix, &[u64])], _n: usize) -> Option<Result<Vec<Vec<u64>>>> {
        None
    }
    /// Exact `W·s mod 2^32` over `Z_{2^32}` (bit-identical to CPU `apply_matrix_ring32`),
    /// or `None` to decline (CPU AVX2 `vpmaddwd` kernel runs).
    /// Used for client-aided private GPU inference: the GPU only sees `x_masked = x + r mod 2^32`,
    /// while a non-colluding helper computes `W·(-r)` from a fresh 32B seed and the client verifies
    /// the reconstructed output with exact lifted `F_{2^61-1}` Freivalds (`<= 2^-61` soundness).
    fn apply_ring32(&self, _m: &QMatrix, _s: &[u32], _n: usize) -> Option<Result<Vec<u32>>> {
        None
    }
}

pub(crate) fn installed_accel() -> Option<&'static dyn Accel> {
    ACCEL.get().map(|b| b.as_ref())
}

/// `[W_i·s_i]` for matrices of one round: one accelerator submission when possible, else
/// each product separately (accelerator per matrix, or the CPU kernel).
pub fn apply_many(jobs: &[(&QMatrix, &[u64])], n: usize) -> Result<Vec<Vec<u64>>> {
    if std::env::var_os("LATENT0_SS_3LIMB").is_none()
        && jobs.iter().all(|(m, _)| m.row_frac.is_some() && m.q4.is_none())
    {
        if let Some(a) = ACCEL.get() {
            if let Some(r) = a.apply16_many(jobs, n) {
                return r;
            }
        }
    }
    jobs.iter().map(|(m, s)| m.apply(s, n)).collect()
}

static ACCEL: std::sync::OnceLock<Box<dyn Accel>> = std::sync::OnceLock::new();

/// Install a process-wide accelerator. Returns false if one was already installed.
pub fn install_accel(a: Box<dyn Accel>) -> bool {
    ACCEL.set(a).is_ok()
}

pub fn accel_installed() -> bool {
    ACCEL.get().is_some()
}

/// Name of the installed accelerator, if any (e.g. `"Apple M3 Max (Metal, IntegratedGpu)"`).
pub fn accel_name() -> Option<&'static str> {
    ACCEL.get().map(|a| a.name())
}

/// Weights loadable 8 at a time as two f64x4 vectors.
trait Wt: Copy + Send + Sync {
    fn f(self) -> f64;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe fn load8(p: *const Self) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d);
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-simd128"))]
#[repr(align(16))]
struct AlignedF64x2([f64; 2]);
impl Wt for i32 {
    fn f(self) -> f64 {
        self as f64
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe fn load8(p: *const Self) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
        use std::arch::x86_64::*;
        unsafe {
            (
                _mm256_cvtepi32_pd(_mm_loadu_si128(p as *const __m128i)),
                _mm256_cvtepi32_pd(_mm_loadu_si128(p.add(4) as *const __m128i)),
            )
        }
    }
}
impl Wt for i16 {
    fn f(self) -> f64 {
        self as f64
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe fn load8(p: *const Self) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
        use std::arch::x86_64::*;
        unsafe {
            let v = _mm256_cvtepi16_epi32(_mm_loadu_si128(p as *const __m128i));
            (
                _mm256_cvtepi32_pd(_mm256_castsi256_si128(v)),
                _mm256_cvtepi32_pd(_mm256_extracti128_si256(v, 1)),
            )
        }
    }
}

/// Limb decomposition of a 61-bit field element: 3 limbs of 21 bits.
/// |W_q| < 2^20, limb < 2^21, cols < 2^12 ⇒ every partial sum < 2^53: exact in f64.
pub const LIMB_BITS: u32 = 21;
pub const LIMBS: usize = 3;

/// Σ_c w[c]·limb_j[c] for 2 tokens × 3 limbs. Exact: integer-valued f64, |partial| < 2^53,
/// so the lane-parallel summation order does not matter.
#[inline]
fn row_dot<W: Wt>(w: &[W], a: &[Vec<f64>; LIMBS], b: &[Vec<f64>; LIMBS]) -> [[f64; LIMBS]; 2] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let n = w.len();
        let full = n / 8 * 8;
        let mut acc = [[_mm256_setzero_pd(); 2]; 6]; // [token*3 + limb][half]
        let (a0, a1, a2, b0, b1, b2) = (
            a[0].as_ptr(),
            a[1].as_ptr(),
            a[2].as_ptr(),
            b[0].as_ptr(),
            b[1].as_ptr(),
            b[2].as_ptr(),
        );
        let wp = w.as_ptr();
        let mut c = 0;
        while c < full {
            let (w0, w1) = W::load8(wp.add(c));
            let ps = [a0, a1, a2, b0, b1, b2];
            for (k, p) in ps.iter().enumerate() {
                acc[k][0] = _mm256_fmadd_pd(w0, _mm256_loadu_pd(p.add(c)), acc[k][0]);
                acc[k][1] = _mm256_fmadd_pd(w1, _mm256_loadu_pd(p.add(c + 4)), acc[k][1]);
            }
            c += 8;
        }
        let mut out = [[0f64; LIMBS]; 2];
        for k in 0..6 {
            let v = _mm256_add_pd(acc[k][0], acc[k][1]);
            let mut lanes = [0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), v);
            let src = if k < 3 { &a[k] } else { &b[k - 3] };
            let mut s: f64 = lanes.iter().sum();
            for cc in full..n {
                s += w[cc].f() * src[cc];
            }
            out[k / 3][k % 3] = s;
        }
        return out;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd128"
    ))]
    unsafe {
        use std::arch::wasm32::*;
        let n = w.len();
        let full = n / 2 * 2;
        let mut acc = [[f64x2_splat(0.0); LIMBS]; 2];
        for c in (0..full).step_by(2) {
            let ws = AlignedF64x2([w[c].f(), w[c + 1].f()]);
            let wv = v128_load(ws.0.as_ptr() as *const v128);
            for t in 0..2 {
                let src = if t == 0 { a } else { b };
                for j in 0..LIMBS {
                    let values = AlignedF64x2([src[j][c], src[j][c + 1]]);
                    let av = v128_load(values.0.as_ptr() as *const v128);
                    acc[t][j] = f64x2_add(acc[t][j], f64x2_mul(wv, av));
                }
            }
        }
        let mut out = [[0.0; LIMBS]; 2];
        for t in 0..2 {
            let src = if t == 0 { a } else { b };
            for j in 0..LIMBS {
                out[t][j] = f64x2_extract_lane::<0>(acc[t][j]) + f64x2_extract_lane::<1>(acc[t][j]);
                for c in full..n {
                    out[t][j] += w[c].f() * src[j][c];
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        let mut out = [[0f64; LIMBS]; 2];
        for (t, src) in [a, b].iter().enumerate() {
            for j in 0..LIMBS {
                out[t][j] = w.iter().zip(&src[j]).map(|(x, y)| x.f() * y).sum();
            }
        }
        out
    }
}

/// Single-token variant of [`row_dot`] (3 accumulator pairs instead of 6).
#[inline]
fn row_dot1<W: Wt>(w: &[W], a: &[Vec<f64>; LIMBS]) -> [f64; LIMBS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let n = w.len();
        let full = n / 8 * 8;
        let mut acc = [[_mm256_setzero_pd(); 2]; 3];
        let ps = [a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr()];
        let wp = w.as_ptr();
        let mut c = 0;
        while c < full {
            let (w0, w1) = W::load8(wp.add(c));
            for k in 0..3 {
                acc[k][0] = _mm256_fmadd_pd(w0, _mm256_loadu_pd(ps[k].add(c)), acc[k][0]);
                acc[k][1] = _mm256_fmadd_pd(w1, _mm256_loadu_pd(ps[k].add(c + 4)), acc[k][1]);
            }
            c += 8;
        }
        let mut out = [0f64; LIMBS];
        for k in 0..3 {
            let v = _mm256_add_pd(acc[k][0], acc[k][1]);
            let mut lanes = [0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), v);
            let mut s: f64 = lanes.iter().sum();
            for cc in full..n {
                s += w[cc].f() * a[k][cc];
            }
            out[k] = s;
        }
        return out;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd128"
    ))]
    unsafe {
        use std::arch::wasm32::*;
        let n = w.len();
        let full = n / 2 * 2;
        let mut acc = [f64x2_splat(0.0); LIMBS];
        for c in (0..full).step_by(2) {
            let ws = AlignedF64x2([w[c].f(), w[c + 1].f()]);
            let wv = v128_load(ws.0.as_ptr() as *const v128);
            for j in 0..LIMBS {
                let values = AlignedF64x2([a[j][c], a[j][c + 1]]);
                let av = v128_load(values.0.as_ptr() as *const v128);
                acc[j] = f64x2_add(acc[j], f64x2_mul(wv, av));
            }
        }
        let mut out = [0.0; LIMBS];
        for j in 0..LIMBS {
            out[j] = f64x2_extract_lane::<0>(acc[j]) + f64x2_extract_lane::<1>(acc[j]);
            for c in full..n {
                out[j] += w[c].f() * a[j][c];
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        std::array::from_fn(|j| w.iter().zip(&a[j]).map(|(x, y)| x.f() * y).sum())
    }
}

/// 16-bit weights: shares split into 2 limbs of 31 bits. f64 accumulation is exact per
/// chunk of 64 columns (2^15 · 2^31 · 64 = 2^52 < 2^53); chunk sums are flushed into exact
/// i64 accumulators (total < 2^15 · 2^31 · 2^16 = 2^62).
const L2_BITS: u32 = 31;
/// Column segment of the 16-bit kernel: |w| < 2^15, limb < 2^31, ≤ 2^16 columns ⇒ |Σ| < 2^62.
const SEG16: usize = 1 << 16;
/// Column tile of the 16-bit kernel (`LATENT0_KERNEL_TILE`, default 2048; at most [`SEG16`]).
fn tile16() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LATENT0_KERNEL_TILE").ok().and_then(|v| v.parse().ok()).unwrap_or(2048).clamp(64, SEG16))
}
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"),
    target_arch = "aarch64"
))]
const CHUNK: usize = 64;

/// x mod p for any i64 (p = 2^61 - 1), branch-light Mersenne reduction.
#[inline(always)]
fn red_i64(x: i64) -> u64 {
    let u = x.unsigned_abs(); // < 2^63
    let mut r = (u & P) + (u >> 61); // < 2^61 + 4
    if r >= P {
        r -= P;
    }
    if x < 0 && r != 0 { P - r } else { r }
}

/// (lo + hi·2^31) mod p for the two 31-bit-limb partial sums of one output.
#[inline(always)]
fn combine_limbs31(lo: i64, hi: i64) -> u64 {
    add(red_i64(lo), mul(red_i64(hi), 1u64 << L2_BITS))
}

/// Σ_c w[c]·limb_j[c] for 1 or 2 tokens × 2 limbs (31-bit). `NT` is a compile-time token
/// count so the accumulators live in registers (a runtime-indexed accumulator array is
/// spilled to the stack, and every FMA then round-trips through memory).
#[inline]
fn row_dot16_2(w: &[i16], a: &[Vec<f64>; 2], b: Option<&[Vec<f64>; 2]>) -> [[i64; 2]; 2] {
    match b {
        Some(b) => row_dot16_n::<2>(w, [a, b]),
        None => {
            let [r] = row_dot16_n::<1>(w, [a]);
            [r, [0; 2]]
        }
    }
}

#[inline(always)]
fn row_dot16_n<const NT: usize>(w: &[i16], srcs: [&[Vec<f64>; 2]; NT]) -> [[i64; 2]; NT] {
    let mut out = [[0i64; 2]; NT];
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let n = w.len();
        let wp = w.as_ptr();
        let full = n / 8 * 8;
        let ps: [[*const f64; 2]; NT] = std::array::from_fn(|t| [srcs[t][0].as_ptr(), srcs[t][1].as_ptr()]);
        for t in 0..NT {
            for j in 0..2 {
                debug_assert!(srcs[t][j].len() >= n);
            }
        }
        // per chunk each half-lane sums CHUNK/8 products < 2^46, so a lane of the two halves
        // stays < 2^50 (exact f64, and within add_exact_i64's 2^51 range)
        let mut iacc = [[_mm256_setzero_si256(); 2]; NT];
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK).min(full);
            let mut acc = [[[_mm256_setzero_pd(); 2]; 2]; NT]; // [token][limb][half]
            let mut c = c0;
            while c < c1 {
                let (w0, w1) = <i16 as Wt>::load8(wp.add(c));
                for t in 0..NT {
                    for j in 0..2 {
                        acc[t][j][0] = _mm256_fmadd_pd(w0, _mm256_loadu_pd(ps[t][j].add(c)), acc[t][j][0]);
                        acc[t][j][1] = _mm256_fmadd_pd(w1, _mm256_loadu_pd(ps[t][j].add(c + 4)), acc[t][j][1]);
                    }
                }
                c += 8;
            }
            for t in 0..NT {
                for j in 0..2 {
                    iacc[t][j] = add_exact_i64(iacc[t][j], _mm256_add_pd(acc[t][j][0], acc[t][j][1]));
                }
            }
            c0 = c1;
        }
        for t in 0..NT {
            for j in 0..2 {
                out[t][j] = hsum_i64(iacc[t][j]);
                for cc in full..n {
                    out[t][j] += (w[cc] as f64 * srcs[t][j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = w.len();
        let wp = w.as_ptr();
        let full = n / 4 * 4;
        let ps: [[*const f64; 2]; NT] =
            std::array::from_fn(|t| [srcs[t][0].as_ptr(), srcs[t][1].as_ptr()]);
        let mut iacc = [[vdupq_n_s64(0); 2]; NT];
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK).min(full);
            let mut acc = [[[vdupq_n_f64(0.0); 2]; 2]; NT];
            let mut c = c0;
            while c < c1 {
                let w32 = vmovl_s16(vld1_s16(wp.add(c)));
                let w0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(w32)));
                let w1 = vcvtq_f64_s64(vmovl_high_s32(w32));
                for t in 0..NT {
                    for j in 0..2 {
                        let a0 = vld1q_f64(ps[t][j].add(c));
                        let a1 = vld1q_f64(ps[t][j].add(c + 2));
                        acc[t][j][0] = vfmaq_f64(acc[t][j][0], w0, a0);
                        acc[t][j][1] = vfmaq_f64(acc[t][j][1], w1, a1);
                    }
                }
                c += 4;
            }
            for t in 0..NT {
                for j in 0..2 {
                    let s = vaddq_f64(acc[t][j][0], acc[t][j][1]);
                    iacc[t][j] = vaddq_s64(iacc[t][j], vcvtq_s64_f64(s));
                }
            }
            c0 = c1;
        }
        for t in 0..NT {
            for j in 0..2 {
                out[t][j] = vgetq_lane_s64::<0>(iacc[t][j]) + vgetq_lane_s64::<1>(iacc[t][j]);
                for cc in full..n {
                    out[t][j] += (w[cc] as f64 * srcs[t][j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        for t in 0..NT {
            for j in 0..2 {
                out[t][j] = w
                    .iter()
                    .zip(&srcs[t][j])
                    .map(|(x, y)| (*x as f64 * y) as i64)
                    .sum();
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_1x4_avx512(ws: [&[i16]; 4], src: &[Vec<f64>; 2]) -> [[i64; 2]; 4] {
    use std::arch::x86_64::*;
    // 8 lanes: 1024/8 = 128 products per lane; 128 * 32767 * (2^31 - 1) < 2^53 (exact in f64 & cvtpd_epi64).
    const CHUNK_512: usize = 1024;
    let n = ws[0].len();
    let full = n / 8 * 8;
    let wps: [*const i16; 4] = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
    let (p0, p1) = (src[0].as_ptr(), src[1].as_ptr());
    let mut iacc = [[_mm512_setzero_si512(); 2]; 4];
    let mut c0 = 0;
    while c0 < full {
        let c1 = (c0 + CHUNK_512).min(full);
        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
        let mut c = c0;
        while c < c1 {
            unsafe {
                let a0 = _mm512_loadu_pd(p0.add(c));
                let a1 = _mm512_loadu_pd(p1.add(c));
                for r in 0..4 {
                    let w16 = _mm_loadu_si128(wps[r].add(c) as *const __m128i);
                    let wv = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(w16));
                    acc[r][0] = _mm512_fmadd_pd(wv, a0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_pd(wv, a1, acc[r][1]);
                }
            }
            c += 8;
        }
        for r in 0..4 {
            iacc[r][0] = _mm512_add_epi64(iacc[r][0], _mm512_cvtpd_epi64(acc[r][0]));
            iacc[r][1] = _mm512_add_epi64(iacc[r][1], _mm512_cvtpd_epi64(acc[r][1]));
        }
        c0 = c1;
    }
    let mut out = [[0i64; 2]; 4];
    for r in 0..4 {
        for j in 0..2 {
            let mut lanes = [0i64; 8];
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, iacc[r][j]) };
            let mut s: i64 = lanes.iter().sum();
            for cc in full..n {
                s += (ws[r][cc] as f64 * src[j][cc]) as i64;
            }
            out[r][j] = s;
        }
    }
    out
}

/// 2-row × 4-token AVX-512 kernel: 16 ZMM accumulators (fits cleanly in 32 ZMM registers with
/// zero spills), 8-wide f64 FMA, reuses each loaded input limb across 2 weight rows AND each
/// loaded weight across 4 tokens (`0.625` loads/FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_2r4t_avx512(ws: [&[i16]; 2], l: [&[Vec<f64>; 2]; 4]) -> [[[i64; 2]; 4]; 2] {
    use std::arch::x86_64::*;
    const CHUNK_512: usize = 1024;
    let n = ws[0].len();
    let full = n / 8 * 8;
    let (wp0, wp1) = (ws[0].as_ptr(), ws[1].as_ptr());
    let ps: [[*const f64; 2]; 4] = std::array::from_fn(|t| [l[t][0].as_ptr(), l[t][1].as_ptr()]);
    let mut out = [[[0i64; 2]; 4]; 2];
    let mut c0 = 0;
    while c0 < full {
        let c1 = (c0 + CHUNK_512).min(full);
        let mut acc = [[[_mm512_setzero_pd(); 2]; 4]; 2];
        let mut c = c0;
        while c < c1 {
            unsafe {
                let w0 = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128(wp0.add(c) as *const __m128i)));
                let w1 = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128(wp1.add(c) as *const __m128i)));
                for t in 0..4 {
                    let a0 = _mm512_loadu_pd(ps[t][0].add(c));
                    let a1 = _mm512_loadu_pd(ps[t][1].add(c));
                    acc[0][t][0] = _mm512_fmadd_pd(w0, a0, acc[0][t][0]);
                    acc[0][t][1] = _mm512_fmadd_pd(w0, a1, acc[0][t][1]);
                    acc[1][t][0] = _mm512_fmadd_pd(w1, a0, acc[1][t][0]);
                    acc[1][t][1] = _mm512_fmadd_pd(w1, a1, acc[1][t][1]);
                }
            }
            c += 8;
        }
        for r in 0..2 {
            for t in 0..4 {
                for j in 0..2 {
                    let mut lanes = [0i64; 8];
                    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, _mm512_cvtpd_epi64(acc[r][t][j])) };
                    out[r][t][j] += lanes.iter().sum::<i64>();
                }
            }
        }
        c0 = c1;
    }
    for r in 0..2 {
        for t in 0..4 {
            for j in 0..2 {
                for cc in full..n {
                    out[r][t][j] += (ws[r][cc] as f64 * l[t][j][cc]) as i64;
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_2x4_avx512(w: &[i16], l: [&[Vec<f64>; 2]; 4]) -> [[i64; 2]; 4] {
    use std::arch::x86_64::*;
    const CHUNK_512: usize = 1024;
    let n = w.len();
    let full = n / 8 * 8;
    let wp = w.as_ptr();
    let ps: [[*const f64; 2]; 4] = std::array::from_fn(|t| [l[t][0].as_ptr(), l[t][1].as_ptr()]);
    let mut iacc = [[_mm512_setzero_si512(); 2]; 4];
    let mut c0 = 0;
    while c0 < full {
        let c1 = (c0 + CHUNK_512).min(full);
        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
        let mut c = c0;
        while c < c1 {
            unsafe {
                let w16 = _mm_loadu_si128(wp.add(c) as *const __m128i);
                let wv = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(w16));
                for t in 0..4 {
                    acc[t][0] = _mm512_fmadd_pd(wv, _mm512_loadu_pd(ps[t][0].add(c)), acc[t][0]);
                    acc[t][1] = _mm512_fmadd_pd(wv, _mm512_loadu_pd(ps[t][1].add(c)), acc[t][1]);
                }
            }
            c += 8;
        }
        for t in 0..4 {
            iacc[t][0] = _mm512_add_epi64(iacc[t][0], _mm512_cvtpd_epi64(acc[t][0]));
            iacc[t][1] = _mm512_add_epi64(iacc[t][1], _mm512_cvtpd_epi64(acc[t][1]));
        }
        c0 = c1;
    }
    let mut out = [[0i64; 2]; 4];
    for t in 0..4 {
        for j in 0..2 {
            let mut lanes = [0i64; 8];
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, iacc[t][j]) };
            let mut s: i64 = lanes.iter().sum();
            for cc in full..n {
                s += (w[cc] as f64 * l[t][j][cc]) as i64;
            }
            out[t][j] = s;
        }
    }
    out
}

/// 2-row × 2-token kernel: reuses each input limb across 2 weight rows AND each weight across
/// 2 tokens (`0.75` L1 loads/FMA vs `1.125` for 1×4), keeping only 8 YMM accumulators live.
#[inline]
fn row_dot16_2r2t(ws: [&[i16]; 2], l: [&[Vec<f64>; 2]; 2]) -> [[[i64; 2]; 2]; 2] {
    let n = ws[0].len();
    let mut out = [[[0i64; 2]; 2]; 2];
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        // 4 lanes: 128/4 = 32 products per lane; 32 * 32767 * (2^31 - 1) < 2^51 (exact in add_exact_i64).
        const CHUNK_4: usize = 128;
        let full = n / 4 * 4;
        let (wp0, wp1) = (ws[0].as_ptr(), ws[1].as_ptr());
        let (p00, p01) = (l[0][0].as_ptr(), l[0][1].as_ptr());
        let (p10, p11) = (l[1][0].as_ptr(), l[1][1].as_ptr());
        let zero = _mm256_setzero_si256();
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK_4).min(full);
            let mut acc = [[[_mm256_setzero_pd(); 2]; 2]; 2];
            let mut c = c0;
            while c < c1 {
                let w0 = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadl_epi64(wp0.add(c) as *const __m128i)));
                let w1 = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadl_epi64(wp1.add(c) as *const __m128i)));
                let a00 = _mm256_loadu_pd(p00.add(c));
                let a01 = _mm256_loadu_pd(p01.add(c));
                acc[0][0][0] = _mm256_fmadd_pd(w0, a00, acc[0][0][0]);
                acc[0][0][1] = _mm256_fmadd_pd(w0, a01, acc[0][0][1]);
                acc[1][0][0] = _mm256_fmadd_pd(w1, a00, acc[1][0][0]);
                acc[1][0][1] = _mm256_fmadd_pd(w1, a01, acc[1][0][1]);
                let a10 = _mm256_loadu_pd(p10.add(c));
                let a11 = _mm256_loadu_pd(p11.add(c));
                acc[0][1][0] = _mm256_fmadd_pd(w0, a10, acc[0][1][0]);
                acc[0][1][1] = _mm256_fmadd_pd(w0, a11, acc[0][1][1]);
                acc[1][1][0] = _mm256_fmadd_pd(w1, a10, acc[1][1][0]);
                acc[1][1][1] = _mm256_fmadd_pd(w1, a11, acc[1][1][1]);
                c += 4;
            }
            for r in 0..2 {
                for t in 0..2 {
                    out[r][t][0] += hsum_i64(add_exact_i64(zero, acc[r][t][0]));
                    out[r][t][1] += hsum_i64(add_exact_i64(zero, acc[r][t][1]));
                }
            }
            c0 = c1;
        }
        for r in 0..2 {
            for t in 0..2 {
                for j in 0..2 {
                    for cc in full..n {
                        out[r][t][j] += (ws[r][cc] as f64 * l[t][j][cc]) as i64;
                    }
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        for r in 0..2 {
            let s = row_dot16_n::<2>(ws[r], l);
            out[r] = s;
        }
        out
    }
}

/// 4-row × 1-token variant of [`row_dot16_n`]: loads each pair of input limbs ONCE and
/// multiplies against 4 weight rows simultaneously, cutting L1/L2 input limb traffic 4×
/// and saturating AVX-512 / AVX2 / Apple Silicon NEON FMA pipelines on single-token decode.
#[inline]
fn row_dot16_1x4(ws: [&[i16]; 4], src: &[Vec<f64>; 2]) -> [[i64; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { row_dot16_1x4_avx512(ws, src) };
    }
    let n = ws[0].len();
    let mut out = [[0i64; 2]; 4];
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        const CHUNK_4: usize = 128;
        let full = n / 4 * 4;
        let wps: [*const i16; 4] = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
        let (p0, p1) = (src[0].as_ptr(), src[1].as_ptr());
        debug_assert!(src[0].len() >= n && src[1].len() >= n);
        let zero = _mm256_setzero_si256();
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK_4).min(full);
            let mut acc = [[_mm256_setzero_pd(); 2]; 4];
            let mut c = c0;
            while c < c1 {
                let a0 = _mm256_loadu_pd(p0.add(c));
                let a1 = _mm256_loadu_pd(p1.add(c));
                for r in 0..4 {
                    let wv = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadl_epi64(
                        wps[r].add(c) as *const __m128i,
                    )));
                    acc[r][0] = _mm256_fmadd_pd(wv, a0, acc[r][0]);
                    acc[r][1] = _mm256_fmadd_pd(wv, a1, acc[r][1]);
                }
                c += 4;
            }
            for r in 0..4 {
                out[r][0] += hsum_i64(add_exact_i64(zero, acc[r][0]));
                out[r][1] += hsum_i64(add_exact_i64(zero, acc[r][1]));
            }
            c0 = c1;
        }
        for r in 0..4 {
            for j in 0..2 {
                for cc in full..n {
                    out[r][j] += (ws[r][cc] as f64 * src[j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let full = n / 4 * 4;
        let wps: [*const i16; 4] = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
        let (p0, p1) = (src[0].as_ptr(), src[1].as_ptr());
        let mut iacc = [[vdupq_n_s64(0); 2]; 4];
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK).min(full);
            let mut acc = [[[vdupq_n_f64(0.0); 2]; 2]; 4];
            let mut c = c0;
            while c < c1 {
                let a0_lo = vld1q_f64(p0.add(c));
                let a0_hi = vld1q_f64(p0.add(c + 2));
                let a1_lo = vld1q_f64(p1.add(c));
                let a1_hi = vld1q_f64(p1.add(c + 2));
                for r in 0..4 {
                    let w32 = vmovl_s16(vld1_s16(wps[r].add(c)));
                    let w0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(w32)));
                    let w1 = vcvtq_f64_s64(vmovl_high_s32(w32));
                    acc[r][0][0] = vfmaq_f64(acc[r][0][0], w0, a0_lo);
                    acc[r][0][1] = vfmaq_f64(acc[r][0][1], w1, a0_hi);
                    acc[r][1][0] = vfmaq_f64(acc[r][1][0], w0, a1_lo);
                    acc[r][1][1] = vfmaq_f64(acc[r][1][1], w1, a1_hi);
                }
                c += 4;
            }
            for r in 0..4 {
                for j in 0..2 {
                    let s = vaddq_f64(acc[r][j][0], acc[r][j][1]);
                    iacc[r][j] = vaddq_s64(iacc[r][j], vcvtq_s64_f64(s));
                }
            }
            c0 = c1;
        }
        for r in 0..4 {
            for j in 0..2 {
                out[r][j] = vgetq_lane_s64::<0>(iacc[r][j]) + vgetq_lane_s64::<1>(iacc[r][j]);
                for cc in full..n {
                    out[r][j] += (ws[r][cc] as f64 * src[j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        for r in 0..4 {
            for j in 0..2 {
                out[r][j] = ws[r]
                    .iter()
                    .zip(&src[j])
                    .map(|(x, y)| (*x as f64 * y) as i64)
                    .sum();
            }
        }
        out
    }
}

/// Add an exact integer-valued f64x4 (|lane| < 2^51) to an i64x4 accumulator without leaving
/// vector registers: x + 1.5·2^52 places x in the low mantissa bits, so its bit pattern minus
/// that of 1.5·2^52 is x as i64. Replaces a store + 4 scalar adds + cvt per chunk.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn add_exact_i64(
    acc: std::arch::x86_64::__m256i,
    v: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    unsafe {
        let magic = _mm256_set1_pd(6_755_399_441_055_744.0);
        let bits = _mm256_castpd_si256(_mm256_add_pd(v, magic));
        _mm256_add_epi64(acc, _mm256_sub_epi64(bits, _mm256_castpd_si256(magic)))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn hsum_i64(v: std::arch::x86_64::__m256i) -> i64 {
    let mut lanes = [0i64; 4];
    unsafe { std::arch::x86_64::_mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, v) };
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

/// 4-token variant of [`row_dot16_2`]: each weight load feeds 4 tokens × 2 limbs = 8 FMAs.
/// Uses AVX-512 (32 ZMM registers, 8-wide f64 FMA, hardware f64->i64) when available, else
/// spill-free AVX2 (keeps only 8 accumulators live in the inner loop, 8 weights/iter) or NEON.
#[inline]
fn row_dot16_2x4(w: &[i16], l: [&[Vec<f64>; 2]; 4]) -> [[i64; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { row_dot16_2x4_avx512(w, l) };
    }
    let n = w.len();
    let mut out = [[0i64; 2]; 4];
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let wp = w.as_ptr();
        let full = n / 8 * 8;
        let ps: [[*const f64; 2]; 4] =
            std::array::from_fn(|t| [l[t][0].as_ptr(), l[t][1].as_ptr()]);
        let zero = _mm256_setzero_si256();
        let mut c0 = 0;
        // per chunk each lane sums CHUNK/4 products < 2^46: < 2^50, exact.
        // Keeping only `acc[4][2]` (8 YMMs) live in the hot loop prevents YMM register spills!
        while c0 < full {
            let c1 = (c0 + CHUNK).min(full);
            let mut acc = [[_mm256_setzero_pd(); 2]; 4];
            let mut c = c0;
            while c < c1 {
                let w32 = _mm256_cvtepi16_epi32(_mm_loadu_si128(wp.add(c) as *const __m128i));
                let w0 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w32));
                let w1 = _mm256_cvtepi32_pd(_mm256_extracti128_si256(w32, 1));
                for t in 0..4 {
                    acc[t][0] = _mm256_fmadd_pd(w0, _mm256_loadu_pd(ps[t][0].add(c)), acc[t][0]);
                    acc[t][1] = _mm256_fmadd_pd(w0, _mm256_loadu_pd(ps[t][1].add(c)), acc[t][1]);
                    acc[t][0] = _mm256_fmadd_pd(w1, _mm256_loadu_pd(ps[t][0].add(c + 4)), acc[t][0]);
                    acc[t][1] = _mm256_fmadd_pd(w1, _mm256_loadu_pd(ps[t][1].add(c + 4)), acc[t][1]);
                }
                c += 8;
            }
            for t in 0..4 {
                out[t][0] += hsum_i64(add_exact_i64(zero, acc[t][0]));
                out[t][1] += hsum_i64(add_exact_i64(zero, acc[t][1]));
            }
            c0 = c1;
        }
        for t in 0..4 {
            for j in 0..2 {
                for cc in full..n {
                    out[t][j] += (w[cc] as f64 * l[t][j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = w.len();
        let wp = w.as_ptr();
        let full = n / 4 * 4;
        let ps: [[*const f64; 2]; 4] =
            std::array::from_fn(|t| [l[t][0].as_ptr(), l[t][1].as_ptr()]);
        let mut iacc = [[vdupq_n_s64(0); 2]; 4];
        let mut c0 = 0;
        while c0 < full {
            let c1 = (c0 + CHUNK).min(full);
            let mut acc = [[[vdupq_n_f64(0.0); 2]; 2]; 4];
            let mut c = c0;
            while c < c1 {
                let w32 = vmovl_s16(vld1_s16(wp.add(c)));
                let w0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(w32)));
                let w1 = vcvtq_f64_s64(vmovl_high_s32(w32));
                for t in 0..4 {
                    acc[t][0][0] = vfmaq_f64(acc[t][0][0], w0, vld1q_f64(ps[t][0].add(c)));
                    acc[t][0][1] = vfmaq_f64(acc[t][0][1], w1, vld1q_f64(ps[t][0].add(c + 2)));
                    acc[t][1][0] = vfmaq_f64(acc[t][1][0], w0, vld1q_f64(ps[t][1].add(c)));
                    acc[t][1][1] = vfmaq_f64(acc[t][1][1], w1, vld1q_f64(ps[t][1].add(c + 2)));
                }
                c += 4;
            }
            for t in 0..4 {
                for j in 0..2 {
                    let s = vaddq_f64(acc[t][j][0], acc[t][j][1]);
                    iacc[t][j] = vaddq_s64(iacc[t][j], vcvtq_s64_f64(s));
                }
            }
            c0 = c1;
        }
        for t in 0..4 {
            for j in 0..2 {
                out[t][j] = vgetq_lane_s64::<0>(iacc[t][j]) + vgetq_lane_s64::<1>(iacc[t][j]);
                for cc in full..n {
                    out[t][j] += (w[cc] as f64 * l[t][j][cc]) as i64;
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        for t in 0..4 {
            for j in 0..2 {
                out[t][j] = w
                    .iter()
                    .zip(&l[t][j])
                    .map(|(x, y)| (*x as f64 * y) as i64)
                    .sum();
            }
        }
        out
    }
}

impl QMatrix {
    pub fn new(w: &[f32], rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            ((1u64 << wbits()) as f64) * ((1u64 << LIMB_BITS) as f64) * cols as f64
                <= 2f64.powi(53),
            "cols too large for exact limb arithmetic at wbits {}",
            wbits()
        );
        let frac = weight_frac(w);
        let s = 2f64.powi(frac);
        let lim = (1i64 << wbits()) as f64 - 1.0;
        let q: Vec<i32> = w
            .iter()
            .map(|v| (*v as f64 * s).round().clamp(-lim, lim) as i32)
            .collect();
        Ok(Self {
            rows,
            cols,
            frac,
            w: q,
            w16: W16::default(),
            q4: None,
            row_frac: None,
            align_delta: None,
            accel: Default::default(),
        })
    }

    /// Native packed INT4 grouped quantization (`q4_g32`, exact over F_P).
    pub fn new_q4_g32(w: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let (q4m, rf) = q4::Q4Matrix::quantize_rows(w, rows, cols)?;
        let frac = *rf.iter().min().unwrap_or(&0);
        Ok(Self {
            rows,
            cols,
            frac,
            w: Vec::new(),
            w16: W16::default(),
            q4: Some(q4m),
            row_frac: Some(rf),
            align_delta: None,
            accel: Default::default(),
        })
    }

    /// Chunked `q4_g32` quantization (streams large matrices without holding full f32 in RAM).
    pub fn new_q4_g32_chunked(
        rows: usize,
        cols: usize,
        chunk: usize,
        rows_at: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let (q4m, rf) = q4::Q4Matrix::quantize_chunked(rows, cols, chunk, rows_at)?;
        let frac = *rf.iter().min().unwrap_or(&0);
        Ok(Self {
            rows,
            cols,
            frac,
            w: Vec::new(),
            w16: W16::default(),
            q4: Some(q4m),
            row_frac: Some(rf),
            align_delta: None,
            accel: Default::default(),
        })
    }

    #[inline]
    pub fn is_q4(&self) -> bool {
        self.q4.is_some()
    }

    #[inline]
    pub fn dtype_str(&self) -> &'static str {
        if self.q4.is_some() {
            "q4_g32"
        } else if self.row_frac.is_some() {
            "i16"
        } else {
            "i32"
        }
    }

    /// 16-bit weights with a scale per row (each row uses its own full 15-bit range).
    /// |W_q| < 2^15; any width up to 2^24 columns (the kernel works in exact 2^16-column segments).
    /// [`QMatrix::new_rows16`] fed `chunk` rows at a time by `rows_at(first_row, n)` (each row
    /// is quantised on its own, so the result is identical); the full f32 matrix never exists
    /// (a 72B LM head is 5 GB in f32).
    pub fn new_rows16_chunked(rows: usize, cols: usize, chunk: usize, mut rows_at: impl FnMut(usize, usize) -> Result<Vec<f32>>) -> Result<Self> {
        ensure!(cols <= 1 << 24, "cols too large");
        let mut w16: Vec<i16> = Vec::with_capacity(rows * cols);
        let mut rf = Vec::with_capacity(rows);
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.max(1).min(rows - r0);
            let part = rows_at(r0, n)?;
            ensure!(part.len() == n * cols, "chunk has the wrong size");
            let q = Self::new_rows16(&part, n, cols)?;
            match &q.w16 {
                W16::Owned(v) => w16.extend_from_slice(v),
                _ => anyhow::bail!("unexpected non-owned storage"),
            }
            rf.extend(q.row_frac.unwrap_or_default());
            r0 += n;
        }
        let frac = *rf.iter().min().unwrap_or(&0);
        Ok(Self { rows, cols, frac, w: Vec::new(), w16: w16.into(), q4: None, row_frac: Some(rf), align_delta: None, accel: Default::default() })
    }

    pub fn new_rows16(w: &[f32], rows: usize, cols: usize) -> Result<Self> {
        ensure!(cols <= 1 << 24, "cols too large");
        let mut w16 = Vec::with_capacity(rows * cols);
        let mut rf = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let m = row.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30) as f64;
            let mut f = 15 - m.log2().ceil() as i32;
            while m * 2f64.powi(f + 1) <= 32767.0 {
                f += 1;
            }
            while m * 2f64.powi(f) > 32767.0 {
                f -= 1;
            }
            let sc = 2f64.powi(f);
            w16.extend(
                row.iter()
                    .map(|v| (*v as f64 * sc).round().clamp(-32767.0, 32767.0) as i16),
            );
            rf.push(f);
        }
        let frac = *rf.iter().min().unwrap();
        Ok(Self {
            rows,
            cols,
            frac,
            w: Vec::new(),
            w16: w16.into(),
            q4: None,
            row_frac: Some(rf),
            align_delta: None,
            accel: Default::default(),
        })
    }

    /// 16-bit fused cross-term matrix whose row scales are tied to a partner matrix:
    /// frac(r) = partner(r) + δ with the largest δ such that every row still fits in 16 bits.
    /// The client then encodes the two input blocks with scales differing by exactly δ, so
    /// P·a and W·h land on the same per-row scale and the party can simply add them.
    pub fn new_rows16_aligned(
        w: &[f32],
        rows: usize,
        cols: usize,
        partner: &[i32],
    ) -> Result<Self> {
        ensure!(partner.len() == rows, "partner row count");
        let mut delta = i32::MAX;
        for r in 0..rows {
            let m = w[r * cols..(r + 1) * cols]
                .iter()
                .fold(0f32, |a, b| a.max(b.abs()))
                .max(1e-30) as f64;
            let mut f = 15 - m.log2().ceil() as i32;
            while m * 2f64.powi(f + 1) <= 32767.0 {
                f += 1;
            }
            while m * 2f64.powi(f) > 32767.0 {
                f -= 1;
            }
            delta = delta.min(f - partner[r]);
        }
        let rf: Vec<i32> = partner.iter().map(|p| p + delta).collect();
        let mut w16 = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = 2f64.powi(rf[r]);
            w16.extend(
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|v| (*v as f64 * sc).round().clamp(-32767.0, 32767.0) as i16),
            );
        }
        let frac = *rf.iter().min().unwrap();
        Ok(Self {
            rows,
            cols,
            frac,
            w: Vec::new(),
            w16: w16.into(),
            q4: None,
            row_frac: Some(rf),
            align_delta: Some(delta),
            accel: Default::default(),
        })
    }

    /// Weight bit-width bound used for activation-scale headroom.
    pub fn wbits_of(&self) -> i32 {
        if self.q4.is_some() || self.row_frac.is_some() { 15 } else { wbits() }
    }

    /// max_r ‖W_q[r, :]‖₂ of the integer matrix (rounded up): with Cauchy–Schwarz this
    /// gives a rigorous bound |W_q x| ≤ N·‖x‖₂ on every output of a round.
    pub fn max_row_norm(&self) -> f64 {
        if let Some(ref q4m) = self.q4 {
            return q4m.max_row_norm();
        }
        let mut best = 0f64;
        for r in 0..self.rows {
            let s: f64 = (0..self.cols)
                .map(|c| {
                    let v = self.get(r, c) as f64;
                    v * v
                })
                .sum();
            best = best.max(s);
        }
        best.sqrt() * (1.0 + 1e-12) + 1.0
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> i64 {
        if let Some(ref q4m) = self.q4 {
            return q4m.get(r, c);
        }
        if self.row_frac.is_some() {
            if let Some(p) = self.w16.packed4x8_slice() {
                let full_rows = (self.rows / 4) * 4;
                if r < full_rows {
                    let cb_total = self.cols / 8;
                    let idx = ((r / 4) * cb_total + (c / 8)) * 32 + (r % 4) * 8 + (c % 8);
                    p[idx] as i64
                } else {
                    p[r * self.cols + c] as i64
                }
            } else {
                self.w16[r * self.cols + c] as i64
            }
        } else {
            self.w[r * self.cols + c] as i64
        }
    }

    /// Reorder weights in-place into CPU cache-line panels (`Packed4x128` for `q4_g128`,
    /// `Packed4x8` for `i16`), exact same RAM footprint, zero extra bytes once source drops.
    pub fn pack4x8(&mut self) -> bool {
        if let Some(ref mut q4m) = self.q4 {
            return q4m.pack4x32();
        }
        if self.row_frac.is_none() || self.w16.is_packed4x8() {
            return self.w16.is_packed4x8();
        }
        if self.rows < 4 || self.cols < 8 || self.cols % 8 != 0 {
            return false;
        }
        let rows = self.rows;
        let cols = self.cols;
        let full_rows = (rows / 4) * 4;
        let cb_total = cols / 8;
        let mut packed = vec![0i16; rows * cols];
        {
            let src = &*self.w16;
            use rayon::prelude::*;
            packed[..full_rows * cols]
                .par_chunks_mut(4 * cols)
                .enumerate()
                .for_each(|(rb, dst_band)| {
                    let r0 = rb * 4;
                    for cb in 0..cb_total {
                        let c0 = cb * 8;
                        let dst = &mut dst_band[cb * 32..(cb + 1) * 32];
                        for rr in 0..4 {
                            let s0 = (r0 + rr) * cols + c0;
                            dst[rr * 8..(rr + 1) * 8].copy_from_slice(&src[s0..s0 + 8]);
                        }
                    }
                });
            if full_rows < rows {
                packed[full_rows * cols..].copy_from_slice(&src[full_rows * cols..]);
            }
        }
        self.w16 = W16::Packed4x8(packed);
        true
    }
}

/// Contiguous 64-byte cache-line kernel for 4-row × 8-col prepacked weights (`W16::Packed4x8`).
/// Streams ONE contiguous cache line (32 × i16 = 64 B) per 8 columns instead of 4 strided pointers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_1x4_packed_avx512(panels: &[i16], a0_s: &[f64], a1_s: &[f64]) -> [[i64; 2]; 4] {
    use std::arch::x86_64::*;
    const CHUNK_512: usize = 1024;
    let n = a0_s.len();
    debug_assert_eq!(n % 8, 0);
    debug_assert!(panels.len() >= n * 4);
    let mut wp = panels.as_ptr();
    let (p0, p1) = (a0_s.as_ptr(), a1_s.as_ptr());
    let mut iacc = [[_mm512_setzero_si512(); 2]; 4];
    let mut c0 = 0usize;
    while c0 < n {
        let c1 = (c0 + CHUNK_512).min(n);
        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
        let mut c = c0;
        while c < c1 {
            unsafe {
                let a0 = _mm512_loadu_pd(p0.add(c));
                let a1 = _mm512_loadu_pd(p1.add(c));
                for r in 0..4 {
                    let wv = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                        wp.add(r * 8) as *const __m128i,
                    )));
                    acc[r][0] = _mm512_fmadd_pd(wv, a0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_pd(wv, a1, acc[r][1]);
                }
                wp = wp.add(32);
            }
            c += 8;
        }
        for r in 0..4 {
            iacc[r][0] = _mm512_add_epi64(iacc[r][0], _mm512_cvtpd_epi64(acc[r][0]));
            iacc[r][1] = _mm512_add_epi64(iacc[r][1], _mm512_cvtpd_epi64(acc[r][1]));
        }
        c0 = c1;
    }
    let mut out = [[0i64; 2]; 4];
    for r in 0..4 {
        for j in 0..2 {
            let mut lanes = [0i64; 8];
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, iacc[r][j]) };
            out[r][j] = lanes.iter().sum();
        }
    }
    out
}

#[inline]
fn row_dot16_1x4_packed(panels: &[i16], a0_s: &[f64], a1_s: &[f64]) -> [[i64; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { row_dot16_1x4_packed_avx512(panels, a0_s, a1_s) };
    }
    let n = a0_s.len();
    debug_assert_eq!(n % 8, 0);
    let mut out = [[0i64; 2]; 4];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        use std::arch::x86_64::*;
        const CHUNK_4: usize = 128;
        let mut wp = panels.as_ptr();
        let (p0, p1) = (a0_s.as_ptr(), a1_s.as_ptr());
        let zero = _mm256_setzero_si256();
        let mut c0 = 0usize;
        while c0 < n {
            let c1 = (c0 + CHUNK_4).min(n);
            let mut acc = [[_mm256_setzero_pd(); 2]; 4];
            let mut c = c0;
            while c < c1 {
                let a0_lo = _mm256_loadu_pd(p0.add(c));
                let a1_lo = _mm256_loadu_pd(p1.add(c));
                let a0_hi = _mm256_loadu_pd(p0.add(c + 4));
                let a1_hi = _mm256_loadu_pd(p1.add(c + 4));
                for r in 0..4 {
                    let w32 = _mm256_cvtepi16_epi32(_mm_loadu_si128(wp.add(r * 8) as *const __m128i));
                    let w0 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w32));
                    let w1 = _mm256_cvtepi32_pd(_mm256_extracti128_si256(w32, 1));
                    acc[r][0] = _mm256_fmadd_pd(w0, a0_lo, acc[r][0]);
                    acc[r][1] = _mm256_fmadd_pd(w0, a1_lo, acc[r][1]);
                    acc[r][0] = _mm256_fmadd_pd(w1, a0_hi, acc[r][0]);
                    acc[r][1] = _mm256_fmadd_pd(w1, a1_hi, acc[r][1]);
                }
                wp = wp.add(32);
                c += 8;
            }
            for r in 0..4 {
                out[r][0] += hsum_i64(add_exact_i64(zero, acc[r][0]));
                out[r][1] += hsum_i64(add_exact_i64(zero, acc[r][1]));
            }
            c0 = c1;
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut wp = panels.as_ptr();
        let (p0, p1) = (a0_s.as_ptr(), a1_s.as_ptr());
        let mut iacc = [[vdupq_n_s64(0); 2]; 4];
        let mut c0 = 0usize;
        while c0 < n {
            let c1 = (c0 + CHUNK).min(n);
            let mut acc = [[[vdupq_n_f64(0.0); 2]; 2]; 4];
            let mut c = c0;
            while c < c1 {
                for half in 0..2 {
                    let cc = c + half * 4;
                    let a0_lo = vld1q_f64(p0.add(cc));
                    let a0_hi = vld1q_f64(p0.add(cc + 2));
                    let a1_lo = vld1q_f64(p1.add(cc));
                    let a1_hi = vld1q_f64(p1.add(cc + 2));
                    for r in 0..4 {
                        let w32 = vmovl_s16(vld1_s16(wp.add(r * 8 + half * 4)));
                        let w0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(w32)));
                        let w1 = vcvtq_f64_s64(vmovl_high_s32(w32));
                        acc[r][0][0] = vfmaq_f64(acc[r][0][0], w0, a0_lo);
                        acc[r][0][1] = vfmaq_f64(acc[r][0][1], w1, a0_hi);
                        acc[r][1][0] = vfmaq_f64(acc[r][1][0], w0, a1_lo);
                        acc[r][1][1] = vfmaq_f64(acc[r][1][1], w1, a1_hi);
                    }
                }
                wp = wp.add(32);
                c += 8;
            }
            for r in 0..4 {
                for j in 0..2 {
                    let s = vaddq_f64(acc[r][j][0], acc[r][j][1]);
                    iacc[r][j] = vaddq_s64(iacc[r][j], vcvtq_s64_f64(s));
                }
            }
            c0 = c1;
        }
        for r in 0..4 {
            for j in 0..2 {
                out[r][j] = vgetq_lane_s64::<0>(iacc[r][j]) + vgetq_lane_s64::<1>(iacc[r][j]);
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        for cb in 0..(n / 8) {
            let p = &panels[cb * 32..];
            let c0 = cb * 8;
            for r in 0..4 {
                for ci in 0..8 {
                    let w = p[r * 8 + ci] as f64;
                    out[r][0] += (w * a0_s[c0 + ci]) as i64;
                    out[r][1] += (w * a1_s[c0 + ci]) as i64;
                }
            }
        }
        out
    }
}

/// Multi-token (`M = 4` tokens) contiguous 64-byte cache-line kernel for `W16::Packed4x8` on AVX-512.
/// Processes a `512`-column (`4 KiB`, L1d-resident) weight tile once for rows `(0, 1)` and `(2, 3)`
/// across all 4 tokens simultaneously (`25 <= 32` ZMM registers, zero spills, 4× DRAM bandwidth reuse).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_4r_4t_packed_avx512(
    panels: &[i16],
    a0: [&[f64]; 4],
    a1: [&[f64]; 4],
) -> [[[i64; 2]; 4]; 4] {
    use std::arch::x86_64::*;
    const CHUNK_512: usize = 512;
    let n = a0[0].len();
    debug_assert_eq!(n % 8, 0);
    debug_assert!(panels.len() >= n * 4);
    let p0 = [a0[0].as_ptr(), a0[1].as_ptr(), a0[2].as_ptr(), a0[3].as_ptr()];
    let p1 = [a1[0].as_ptr(), a1[1].as_ptr(), a1[2].as_ptr(), a1[3].as_ptr()];
    let mut iacc = [[[_mm512_setzero_si512(); 2]; 4]; 4];
    let mut c0 = 0usize;
    while c0 < n {
        let c1 = (c0 + CHUNK_512).min(n);
        // Pass 1: rows 0 & 1 (streams 4 KiB of 64-byte cache lines into L1d)
        // Pass 2: rows 2 & 3 (100% L1d cache hit on the exact same cache lines!)
        for half in 0..2 {
            let r_off = half * 2;
            let mut acc = [[[_mm512_setzero_pd(); 2]; 4]; 2];
            let mut wp = unsafe { panels.as_ptr().add((c0 / 8) * 32) };
            let mut c = c0;
            while c < c1 {
                unsafe {
                    let x0_0 = _mm512_loadu_pd(p0[0].add(c));
                    let x1_0 = _mm512_loadu_pd(p1[0].add(c));
                    let x0_1 = _mm512_loadu_pd(p0[1].add(c));
                    let x1_1 = _mm512_loadu_pd(p1[1].add(c));
                    let x0_2 = _mm512_loadu_pd(p0[2].add(c));
                    let x1_2 = _mm512_loadu_pd(p1[2].add(c));
                    let x0_3 = _mm512_loadu_pd(p0[3].add(c));
                    let x1_3 = _mm512_loadu_pd(p1[3].add(c));
                    for rr in 0..2 {
                        let wv = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                            wp.add((r_off + rr) * 8) as *const __m128i,
                        )));
                        acc[rr][0][0] = _mm512_fmadd_pd(wv, x0_0, acc[rr][0][0]);
                        acc[rr][0][1] = _mm512_fmadd_pd(wv, x1_0, acc[rr][0][1]);
                        acc[rr][1][0] = _mm512_fmadd_pd(wv, x0_1, acc[rr][1][0]);
                        acc[rr][1][1] = _mm512_fmadd_pd(wv, x1_1, acc[rr][1][1]);
                        acc[rr][2][0] = _mm512_fmadd_pd(wv, x0_2, acc[rr][2][0]);
                        acc[rr][2][1] = _mm512_fmadd_pd(wv, x1_2, acc[rr][2][1]);
                        acc[rr][3][0] = _mm512_fmadd_pd(wv, x0_3, acc[rr][3][0]);
                        acc[rr][3][1] = _mm512_fmadd_pd(wv, x1_3, acc[rr][3][1]);
                    }
                    wp = wp.add(32);
                }
                c += 8;
            }
            for rr in 0..2 {
                for t in 0..4 {
                    iacc[r_off + rr][t][0] = _mm512_add_epi64(iacc[r_off + rr][t][0], _mm512_cvtpd_epi64(acc[rr][t][0]));
                    iacc[r_off + rr][t][1] = _mm512_add_epi64(iacc[r_off + rr][t][1], _mm512_cvtpd_epi64(acc[rr][t][1]));
                }
            }
        }
        c0 = c1;
    }
    let mut out = [[[0i64; 2]; 4]; 4];
    for r in 0..4 {
        for t in 0..4 {
            for j in 0..2 {
                let mut lanes = [0i64; 8];
                unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, iacc[r][t][j]) };
                out[r][t][j] = lanes.iter().sum();
            }
        }
    }
    out
}

/// Multi-token (`M = 2` tokens) contiguous 64-byte cache-line kernel for `W16::Packed4x8` on AVX-512.
/// All 4 rows × 2 tokens × 2 limbs = 16 ZMM accumulators + 4 input ZMMs + 1 weight ZMM = 21 ZMMs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn row_dot16_4r_2t_packed_avx512(
    panels: &[i16],
    a0: [&[f64]; 2],
    a1: [&[f64]; 2],
) -> [[[i64; 2]; 2]; 4] {
    use std::arch::x86_64::*;
    const CHUNK_512: usize = 1024;
    let n = a0[0].len();
    debug_assert_eq!(n % 8, 0);
    debug_assert!(panels.len() >= n * 4);
    let mut wp = panels.as_ptr();
    let (p0_0, p1_0) = (a0[0].as_ptr(), a1[0].as_ptr());
    let (p0_1, p1_1) = (a0[1].as_ptr(), a1[1].as_ptr());
    let mut iacc = [[[_mm512_setzero_si512(); 2]; 2]; 4];
    let mut c0 = 0usize;
    while c0 < n {
        let c1 = (c0 + CHUNK_512).min(n);
        let mut acc = [[[_mm512_setzero_pd(); 2]; 2]; 4];
        let mut c = c0;
        while c < c1 {
            unsafe {
                let x0_0 = _mm512_loadu_pd(p0_0.add(c));
                let x1_0 = _mm512_loadu_pd(p1_0.add(c));
                let x0_1 = _mm512_loadu_pd(p0_1.add(c));
                let x1_1 = _mm512_loadu_pd(p1_1.add(c));
                for r in 0..4 {
                    let wv = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                        wp.add(r * 8) as *const __m128i,
                    )));
                    acc[r][0][0] = _mm512_fmadd_pd(wv, x0_0, acc[r][0][0]);
                    acc[r][0][1] = _mm512_fmadd_pd(wv, x1_0, acc[r][0][1]);
                    acc[r][1][0] = _mm512_fmadd_pd(wv, x0_1, acc[r][1][0]);
                    acc[r][1][1] = _mm512_fmadd_pd(wv, x1_1, acc[r][1][1]);
                }
                wp = wp.add(32);
            }
            c += 8;
        }
        for r in 0..4 {
            for t in 0..2 {
                iacc[r][t][0] = _mm512_add_epi64(iacc[r][t][0], _mm512_cvtpd_epi64(acc[r][t][0]));
                iacc[r][t][1] = _mm512_add_epi64(iacc[r][t][1], _mm512_cvtpd_epi64(acc[r][t][1]));
            }
        }
        c0 = c1;
    }
    let mut out = [[[0i64; 2]; 2]; 4];
    for r in 0..4 {
        for t in 0..2 {
            for j in 0..2 {
                let mut lanes = [0i64; 8];
                unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, iacc[r][t][j]) };
                out[r][t][j] = lanes.iter().sum();
            }
        }
    }
    out
}

#[inline]
fn row_dot16_4r_4t_packed(panels: &[i16], a0: [&[f64]; 4], a1: [&[f64]; 4]) -> [[[i64; 2]; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { row_dot16_4r_4t_packed_avx512(panels, a0, a1) };
    }
    let mut out = [[[0i64; 2]; 4]; 4];
    for t in 0..4 {
        let s = row_dot16_1x4_packed(panels, a0[t], a1[t]);
        for r in 0..4 {
            out[r][t] = s[r];
        }
    }
    out
}

#[inline]
fn row_dot16_4r_2t_packed(panels: &[i16], a0: [&[f64]; 2], a1: [&[f64]; 2]) -> [[[i64; 2]; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { row_dot16_4r_2t_packed_avx512(panels, a0, a1) };
    }
    let mut out = [[[0i64; 2]; 2]; 4];
    for t in 0..2 {
        let s = row_dot16_1x4_packed(panels, a0[t], a1[t]);
        for r in 0..4 {
            out[r][t] = s[r];
        }
    }
    out
}

/// Evaluate `chunk` (row-major `[nr, n]`, rows `r0..r0+nr` across `n` tokens) of a single `QMatrix`
/// against pre-split `f64` limbs `lo_toks`/`hi_toks` (each `n` slices of length `q.cols`),
/// streaming each L1d weight tile ONCE across all `n` tokens (true multi-token weight reuse).
fn apply16_row_block_multi(
    q: &QMatrix,
    r0: usize,
    nr: usize,
    out_rn: &mut [u64],
    lo_toks: &[&[f64]],
    hi_toks: &[&[f64]],
) {
    let n = lo_toks.len();
    let cols = q.cols;
    if n == 1 {
        apply16_row_block_n1(q, r0, out_rn, lo_toks[0], hi_toks[0]);
        return;
    }
    let tile = (tile16().min(SEG16) / 8 * 8).max(8);
    if let Some(p) = q.w16.packed4x8_slice() {
        let cb_total = cols / 8;
        let full_rows = (q.rows / 4) * 4;
        debug_assert_eq!(r0 % 4, 0);
        let mut c0 = 0usize;
        while c0 < cols {
            let c1 = (c0 + tile).min(cols);
            let cb0 = c0 / 8;
            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let off = (rb * cb_total + cb0) * 32;
                let panels = &p[off..];
                let mut t = 0usize;
                while t + 4 <= n {
                    let sums = row_dot16_4r_4t_packed(
                        panels,
                        [
                            &lo_toks[t][c0..c1],
                            &lo_toks[t + 1][c0..c1],
                            &lo_toks[t + 2][c0..c1],
                            &lo_toks[t + 3][c0..c1],
                        ],
                        [
                            &hi_toks[t][c0..c1],
                            &hi_toks[t + 1][c0..c1],
                            &hi_toks[t + 2][c0..c1],
                            &hi_toks[t + 3][c0..c1],
                        ],
                    );
                    for k in 0..4 {
                        let base = (ri + k) * n + t;
                        for dt in 0..4 {
                            out_rn[base + dt] = add(
                                out_rn[base + dt],
                                combine_limbs31(sums[k][dt][0], sums[k][dt][1]),
                            );
                        }
                    }
                    t += 4;
                }
                while t + 2 <= n {
                    let sums = row_dot16_4r_2t_packed(
                        panels,
                        [&lo_toks[t][c0..c1], &lo_toks[t + 1][c0..c1]],
                        [&hi_toks[t][c0..c1], &hi_toks[t + 1][c0..c1]],
                    );
                    for k in 0..4 {
                        let base = (ri + k) * n + t;
                        for dt in 0..2 {
                            out_rn[base + dt] = add(
                                out_rn[base + dt],
                                combine_limbs31(sums[k][dt][0], sums[k][dt][1]),
                            );
                        }
                    }
                    t += 2;
                }
                if t < n {
                    let sums = row_dot16_1x4_packed(panels, &lo_toks[t][c0..c1], &hi_toks[t][c0..c1]);
                    for k in 0..4 {
                        let idx = (ri + k) * n + t;
                        out_rn[idx] = add(out_rn[idx], combine_limbs31(sums[k][0], sums[k][1]));
                    }
                }
                ri += 4;
            }
            if ri < nr {
                let l_toks: Vec<[Vec<f64>; 2]> = (0..n)
                    .map(|t| [lo_toks[t][c0..c1].to_vec(), hi_toks[t][c0..c1].to_vec()])
                    .collect();
                while ri < nr {
                    let r = r0 + ri;
                    let w = &p[r * cols + c0..r * cols + c1];
                    for t in 0..n {
                        let [s] = row_dot16_n::<1>(w, [&l_toks[t]]);
                        let idx = ri * n + t;
                        out_rn[idx] = add(out_rn[idx], combine_limbs31(s[0], s[1]));
                    }
                    ri += 1;
                }
            }
            c0 = c1;
        }
        return;
    }
    let w16 = &*q.w16;
    let mut c0 = 0usize;
    while c0 < cols {
        let c1 = (c0 + tile).min(cols);
        let l_toks: Vec<[Vec<f64>; 2]> = (0..n)
            .map(|t| [lo_toks[t][c0..c1].to_vec(), hi_toks[t][c0..c1].to_vec()])
            .collect();
        let mut ri = 0usize;
        while ri + 4 <= nr {
            let r = r0 + ri;
            let wr = [
                &w16[r * cols + c0..r * cols + c1],
                &w16[(r + 1) * cols + c0..(r + 1) * cols + c1],
                &w16[(r + 2) * cols + c0..(r + 2) * cols + c1],
                &w16[(r + 3) * cols + c0..(r + 3) * cols + c1],
            ];
            for t in 0..n {
                let sums = row_dot16_1x4(wr, &l_toks[t]);
                for k in 0..4 {
                    let idx = (ri + k) * n + t;
                    out_rn[idx] = add(out_rn[idx], combine_limbs31(sums[k][0], sums[k][1]));
                }
            }
            ri += 4;
        }
        while ri < nr {
            let r = r0 + ri;
            let w = &w16[r * cols + c0..r * cols + c1];
            for t in 0..n {
                let [s] = row_dot16_n::<1>(w, [&l_toks[t]]);
                let idx = ri * n + t;
                out_rn[idx] = add(out_rn[idx], combine_limbs31(s[0], s[1]));
            }
            ri += 1;
        }
        c0 = c1;
    }
}

/// Evaluate `chunk` (rows `r0..r0+chunk.len()`) of a single `QMatrix` against pre-split `f64`
/// limbs `(lo, hi)` of length `q.cols` (single-token decode `n = 1`), adding into `chunk` mod P.
fn apply16_row_block_n1(q: &QMatrix, r0: usize, chunk: &mut [u64], lo: &[f64], hi: &[f64]) {
    let nr = chunk.len();
    let cols = q.cols;
    let tile = (tile16().min(SEG16) / 8 * 8).max(8);
    if let Some(p) = q.w16.packed4x8_slice() {
        let cb_total = cols / 8;
        let full_rows = (q.rows / 4) * 4;
        debug_assert_eq!(r0 % 4, 0);
        let mut c0 = 0usize;
        while c0 < cols {
            let c1 = (c0 + tile).min(cols);
            let cb0 = c0 / 8;
            let a0 = &lo[c0..c1];
            let a1 = &hi[c0..c1];
            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let off = (rb * cb_total + cb0) * 32;
                let sums = row_dot16_1x4_packed(&p[off..], a0, a1);
                for k in 0..4 {
                    chunk[ri + k] = add(chunk[ri + k], combine_limbs31(sums[k][0], sums[k][1]));
                }
                ri += 4;
            }
            if ri < nr {
                let l0 = [a0.to_vec(), a1.to_vec()];
                while ri < nr {
                    let r = r0 + ri;
                    let w = &p[r * cols + c0..r * cols + c1];
                    let [s] = row_dot16_n::<1>(w, [&l0]);
                    chunk[ri] = add(chunk[ri], combine_limbs31(s[0], s[1]));
                    ri += 1;
                }
            }
            c0 = c1;
        }
        return;
    }
    let w16 = &*q.w16;
    let mut c0 = 0usize;
    while c0 < cols {
        let c1 = (c0 + tile).min(cols);
        let l0 = [lo[c0..c1].to_vec(), hi[c0..c1].to_vec()];
        let mut ri = 0usize;
        while ri + 4 <= nr {
            let r = r0 + ri;
            let sums = row_dot16_1x4(
                [
                    &w16[r * cols + c0..r * cols + c1],
                    &w16[(r + 1) * cols + c0..(r + 1) * cols + c1],
                    &w16[(r + 2) * cols + c0..(r + 2) * cols + c1],
                    &w16[(r + 3) * cols + c0..(r + 3) * cols + c1],
                ],
                &l0,
            );
            for k in 0..4 {
                chunk[ri + k] = add(chunk[ri + k], combine_limbs31(sums[k][0], sums[k][1]));
            }
            ri += 4;
        }
        while ri < nr {
            let r = r0 + ri;
            let w = &w16[r * cols + c0..r * cols + c1];
            let [s] = row_dot16_n::<1>(w, [&l0]);
            chunk[ri] = add(chunk[ri], combine_limbs31(s[0], s[1]));
            ri += 1;
        }
        c0 = c1;
    }
}

/// Unified single-pass multi-region evaluation for a sharded 16-bit tensor (`y = Σ_reg W_reg · s`).
/// Eliminates per-shard `s.to_vec()` copies, redundant limb decompositions, intermediate output
/// allocations, and 17–68 separate rayon thread-pool barriers per round on large models (7B/30B/32B).
pub fn apply_regions16(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    rows: usize,
    cols: usize,
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(s.len() == n * cols, "apply_regions16: share size mismatch");
    if regions.is_empty() {
        return Ok(vec![0u64; n * rows]);
    }
    if regions.iter().all(|(q, _, _)| q.q4.is_some()) {
        let q4_regs: Vec<(&q4::Q4Matrix, [usize; 2], [usize; 2])> = regions
            .iter()
            .map(|&(q, rw, cw)| (q.q4.as_ref().unwrap(), rw, cw))
            .collect();
        return q4::apply_regions_q4(&q4_regs, rows, cols, s, n);
    }
    let all_i16 = std::env::var_os("LATENT0_SS_3LIMB").is_none()
        && regions.iter().all(|(q, _, _)| q.row_frac.is_some() && q.q4.is_none());
    if n >= 1 && all_i16 && ACCEL.get().is_none() {
        let mask = (1u64 << L2_BITS) - 1;
        let lo: Vec<f64> = s.iter().map(|&v| (v & mask) as f64).collect();
        let hi: Vec<f64> = s.iter().map(|&v| (v >> L2_BITS) as f64).collect();
        use rayon::prelude::*;

        // Fast path A: pure column-split shards (all regions span [0, rows], e.g. `down` 17-64 shards).
        // ONE single rayon dispatch over 64-row blocks; each block sweeps all column shards directly.
        let all_full_rows = regions.iter().all(|(_, rw, _)| *rw == [0, rows]);
        if all_full_rows {
            if n == 1 {
                let mut out = vec![0u64; rows];
                out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
                    let r0 = bi * 64;
                    for &(q, _, [c0, c1]) in regions {
                        apply16_row_block_n1(q, r0, chunk, &lo[c0..c1], &hi[c0..c1]);
                    }
                });
                return Ok(out);
            }
            let mut row_major = vec![0u64; rows * n];
            row_major
                .par_chunks_mut(64 * n)
                .enumerate()
                .for_each(|(bi, chunk)| {
                    let r0 = bi * 64;
                    let nr = chunk.len() / n;
                    let mut lo_t: Vec<&[f64]> = Vec::with_capacity(n);
                    let mut hi_t: Vec<&[f64]> = Vec::with_capacity(n);
                    for &(q, _, [c0, c1]) in regions {
                        lo_t.clear();
                        hi_t.clear();
                        for t in 0..n {
                            lo_t.push(&lo[t * cols + c0..t * cols + c1]);
                            hi_t.push(&hi[t * cols + c0..t * cols + c1]);
                        }
                        apply16_row_block_multi(q, r0, nr, chunk, &lo_t, &hi_t);
                    }
                });
            let mut out = vec![0u64; n * rows];
            for r in 0..rows {
                let row = &row_major[r * n..(r + 1) * n];
                for t in 0..n {
                    out[t * rows + r] = row[t];
                }
            }
            return Ok(out);
        }

        // Fast path B: pure row-split shards (all regions span [0, cols] with disjoint row bands,
        // e.g. `qkv`, `o`, `gu` 17 shards, `lm_head` 68 shards).
        // ONE single rayon dispatch over all 64-row slices writing directly into `out`!
        let all_full_cols = regions.iter().all(|(_, _, cw)| *cw == [0, cols]);
        if all_full_cols {
            let mut sorted: Vec<(&QMatrix, usize, usize)> =
                regions.iter().map(|&(q, [r0, r1], _)| (q, r0, r1)).collect();
            sorted.sort_by_key(|x| x.1);
            let disjoint = sorted.windows(2).all(|w| w[0].2 <= w[1].1)
                && sorted.last().is_none_or(|x| x.2 <= rows);
            if disjoint {
                if n == 1 {
                    let mut out = vec![0u64; rows];
                    let mut tasks: Vec<(&QMatrix, usize, &mut [u64])> = Vec::new();
                    let mut rest: &mut [u64] = &mut out[..];
                    let mut cursor = 0usize;
                    for (q, r0, r1) in sorted {
                        if r0 > cursor {
                            let (_, after) = rest.split_at_mut(r0 - cursor);
                            rest = after;
                        }
                        let (mut reg_slice, after) = rest.split_at_mut(r1 - r0);
                        rest = after;
                        cursor = r1;
                        let mut local_r = 0usize;
                        while !reg_slice.is_empty() {
                            let take = 64.min(reg_slice.len());
                            let (chunk, tail) = reg_slice.split_at_mut(take);
                            tasks.push((q, local_r, chunk));
                            local_r += take;
                            reg_slice = tail;
                        }
                    }
                    tasks.into_par_iter().for_each(|(q, local_r, chunk)| {
                        apply16_row_block_n1(q, local_r, chunk, &lo, &hi);
                    });
                    return Ok(out);
                }
                let lo_t: Vec<&[f64]> = (0..n).map(|t| &lo[t * cols..(t + 1) * cols]).collect();
                let hi_t: Vec<&[f64]> = (0..n).map(|t| &hi[t * cols..(t + 1) * cols]).collect();
                let mut row_major = vec![0u64; rows * n];
                let mut tasks: Vec<(&QMatrix, usize, usize, &mut [u64])> = Vec::new();
                let mut rest: &mut [u64] = &mut row_major[..];
                let mut cursor = 0usize;
                for (q, r0, r1) in sorted {
                    if r0 > cursor {
                        let (_, after) = rest.split_at_mut((r0 - cursor) * n);
                        rest = after;
                    }
                    let (mut reg_slice, after) = rest.split_at_mut((r1 - r0) * n);
                    rest = after;
                    cursor = r1;
                    let mut local_r = 0usize;
                    while !reg_slice.is_empty() {
                        let take_rows = 64.min(reg_slice.len() / n);
                        let (chunk, tail) = reg_slice.split_at_mut(take_rows * n);
                        tasks.push((q, local_r, take_rows, chunk));
                        local_r += take_rows;
                        reg_slice = tail;
                    }
                }
                tasks.into_par_iter().for_each(|(q, local_r, nr, chunk)| {
                    apply16_row_block_multi(q, local_r, nr, chunk, &lo_t, &hi_t);
                });
                let mut out = vec![0u64; n * rows];
                for r in 0..rows {
                    let row = &row_major[r * n..(r + 1) * n];
                    for t in 0..n {
                        out[t * rows + r] = row[t];
                    }
                }
                return Ok(out);
            }
        }
    }

    // General path (n > 1, 2D tiled shards, GPU accelerator, or i32 weights).
    let mut subs: Vec<Vec<u64>> = Vec::with_capacity(regions.len());
    for &(_, _, [c0, c1]) in regions {
        if c0 == 0 && c1 == cols {
            subs.push(s.to_vec());
        } else {
            let mut sub = Vec::with_capacity(n * (c1 - c0));
            for t in 0..n {
                sub.extend_from_slice(&s[t * cols + c0..t * cols + c1]);
            }
            subs.push(sub);
        }
    }
    let jobs: Vec<(&QMatrix, &[u64])> = regions
        .iter()
        .zip(&subs)
        .map(|((q, _, _), sub)| (*q, sub.as_slice()))
        .collect();
    let ys = apply_many(&jobs, n)?;
    let mut out = vec![0u64; n * rows];
    for ((_, [r0, r1], _), y) in regions.iter().zip(ys) {
        let rr = r1 - r0;
        for t in 0..n {
            for j in 0..rr {
                let o = &mut out[t * rows + r0 + j];
                *o = add(*o, y[t * rr + j]);
            }
        }
    }
    Ok(out)
}

/// Sparse row-filtered region evaluation (`y = W[row_ranges, :] · s mod P`) for both `q4_g32`
/// and `i16`/`i32` matrices. Returns compact token-major `[n × sum(a1 - a0)]` outputs without
/// reading or multiplying unselected rows.
pub fn apply_regions_rows(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    total_rows: usize,
    cols: usize,
    row_ranges: &[[usize; 2]],
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(s.len() == n * cols, "apply_regions_rows: share size mismatch");
    let mut active_rows = 0usize;
    let mut range_offsets = Vec::with_capacity(row_ranges.len());
    let mut prev_end = 0usize;
    for &[a0, a1] in row_ranges {
        ensure!(a0 < a1 && a1 <= total_rows && a0 >= prev_end, "apply_regions_rows: bad row ranges");
        range_offsets.push(active_rows);
        active_rows += a1 - a0;
        prev_end = a1;
    }
    if active_rows == 0 || regions.is_empty() || n == 0 {
        return Ok(vec![0u64; n * active_rows]);
    }
    if regions.iter().all(|(q, _, _)| q.q4.is_some()) {
        let q4_regs: Vec<(&q4::Q4Matrix, [usize; 2], [usize; 2])> = regions
            .iter()
            .map(|&(q, rw, cw)| (q.q4.as_ref().unwrap(), rw, cw))
            .collect();
        return q4::apply_regions_q4_rows(&q4_regs, total_rows, cols, row_ranges, s, n);
    }

    // Exact multi-threaded i16 / i32 sparse row evaluation.
    use rayon::prelude::*;
    let mut out = vec![0u64; n * active_rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let clen = c1 - c0;
        for (ri, &[a0, a1]) in row_ranges.iter().enumerate() {
            let ov0 = a0.max(r0);
            let ov1 = a1.min(r1);
            if ov0 >= ov1 {
                continue;
            }
            let len = ov1 - ov0;
            let local_r0 = ov0 - r0;
            let dst_off = range_offsets[ri] + (ov0 - a0);
            let rows_out: Vec<Vec<u64>> = (0..len)
                .into_par_iter()
                .map(|j| {
                    let lr = local_r0 + j;
                    let mut vals = Vec::with_capacity(n);
                    for t in 0..n {
                        let x = &s[t * cols + c0..t * cols + c1];
                        let mut acc = 0i128;
                        for c in 0..clen {
                            acc += (q.weight_at(lr, c) as i128) * (latent0_field::to_signed(x[c]) as i128);
                        }
                        vals.push(reduce_i128(acc));
                    }
                    vals
                })
                .collect();
            for (j, vals) in rows_out.into_iter().enumerate() {
                for t in 0..n {
                    let o = &mut out[t * active_rows + dst_off + j];
                    *o = add(*o, vals[t]);
                }
            }
        }
    }
    Ok(out)
}

/// Sparse column-filtered region evaluation (`y = W[:, col_ranges] · s_compact mod P`) for both
/// `q4_g32` and `i16`/`i32` matrices. Takes compact token-major `s_compact` (`n × sum(b1 - b0)`)
/// and never reads or multiplies unselected columns.
pub fn apply_regions_cols(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    rows: usize,
    total_cols: usize,
    col_ranges: &[[usize; 2]],
    s_compact: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    let mut active_cols = 0usize;
    let mut range_offsets = Vec::with_capacity(col_ranges.len());
    let mut prev_end = 0usize;
    for &[b0, b1] in col_ranges {
        ensure!(b0 < b1 && b1 <= total_cols && b0 >= prev_end, "apply_regions_cols: bad col ranges");
        range_offsets.push(active_cols);
        active_cols += b1 - b0;
        prev_end = b1;
    }
    ensure!(s_compact.len() == n * active_cols, "apply_regions_cols: compact share size mismatch");
    if active_cols == 0 || regions.is_empty() || rows == 0 || n == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    if regions.iter().all(|(q, _, _)| q.q4.is_some()) {
        let q4_regs: Vec<(&q4::Q4Matrix, [usize; 2], [usize; 2])> = regions
            .iter()
            .map(|&(q, rw, cw)| (q.q4.as_ref().unwrap(), rw, cw))
            .collect();
        return q4::apply_regions_q4_cols(&q4_regs, rows, total_cols, col_ranges, s_compact, n);
    }

    // Exact multi-threaded i16 / i32 sparse column evaluation.
    use rayon::prelude::*;
    let mut out = vec![0u64; n * rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let mut col_slices: Vec<(usize, usize, usize)> = Vec::new();
        for (ci, &[b0, b1]) in col_ranges.iter().enumerate() {
            let ov0 = b0.max(c0);
            let ov1 = b1.min(c1);
            if ov0 < ov1 {
                col_slices.push((ov0 - c0, ov1 - c0, range_offsets[ci] + (ov0 - b0)));
            }
        }
        if col_slices.is_empty() {
            continue;
        }
        let rr = r1 - r0;
        let rows_out: Vec<Vec<u64>> = (0..rr)
            .into_par_iter()
            .map(|lr| {
                let mut vals = Vec::with_capacity(n);
                for t in 0..n {
                    let x = &s_compact[t * active_cols..(t + 1) * active_cols];
                    let mut acc = 0i128;
                    for &(lc0, lc1, src_off) in &col_slices {
                        for k in 0..(lc1 - lc0) {
                            acc += (q.weight_at(lr, lc0 + k) as i128) * (latent0_field::to_signed(x[src_off + k]) as i128);
                        }
                    }
                    vals.push(reduce_i128(acc));
                }
                vals
            })
            .collect();
        for (lr, vals) in rows_out.into_iter().enumerate() {
            for t in 0..n {
                let o = &mut out[t * rows + r0 + lr];
                *o = add(*o, vals[t]);
            }
        }
    }
    Ok(out)
}

/// Per-token sparse row-filtered region evaluation (`y[t] = W[token_ranges[t], :] · s[t] mod P`)
/// for both `q4_g32` and `i16`/`i32` matrices.
pub fn apply_regions_token_rows(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    total_rows: usize,
    cols: usize,
    token_ranges: &[Vec<[usize; 2]>],
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(token_ranges.len() == n, "apply_regions_token_rows: token count mismatch");
    ensure!(s.len() == n * cols, "apply_regions_token_rows: share size mismatch");
    if n == 0 || regions.is_empty() {
        return Ok(Vec::new());
    }
    if n == 1 {
        return apply_regions_rows(regions, total_rows, cols, &token_ranges[0], s, 1);
    }
    if regions.iter().all(|(q, _, _)| q.q4.is_some()) {
        let q4_regs: Vec<(&q4::Q4Matrix, [usize; 2], [usize; 2])> = regions
            .iter()
            .map(|&(q, rw, cw)| (q.q4.as_ref().unwrap(), rw, cw))
            .collect();
        return q4::apply_regions_q4_token_rows(&q4_regs, total_rows, cols, token_ranges, s, n);
    }
    let mut tok_lens: Vec<usize> = Vec::with_capacity(n);
    let mut total_out = 0usize;
    for ranges in token_ranges {
        let len: usize = ranges.iter().map(|[a, b]| b - a).sum();
        tok_lens.push(len);
        total_out += len;
    }
    let mut out = vec![0u64; total_out];
    let mut off = 0usize;
    for (t, ranges) in token_ranges.iter().enumerate() {
        let len = tok_lens[t];
        if len > 0 {
            let y = apply_regions_rows(regions, total_rows, cols, ranges, &s[t * cols..(t + 1) * cols], 1)?;
            ensure!(y.len() == len, "apply_regions_token_rows: per-token row count mismatch");
            out[off..off + len].copy_from_slice(&y);
            off += len;
        }
    }
    Ok(out)
}

/// Per-token sparse column-filtered region evaluation (`y[t] = W[:, token_ranges[t]] · s[t] mod P`)
/// for both `q4_g32` and `i16`/`i32` matrices.
pub fn apply_regions_token_cols(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    rows: usize,
    total_cols: usize,
    token_ranges: &[Vec<[usize; 2]>],
    s_compact: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(token_ranges.len() == n, "apply_regions_token_cols: token count mismatch");
    if n == 0 || regions.is_empty() || rows == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    if n == 1 {
        if token_ranges[0].is_empty() {
            return Ok(vec![0u64; rows]);
        }
        return apply_regions_cols(regions, rows, total_cols, &token_ranges[0], s_compact, 1);
    }
    if regions.iter().all(|(q, _, _)| q.q4.is_some()) {
        let q4_regs: Vec<(&q4::Q4Matrix, [usize; 2], [usize; 2])> = regions
            .iter()
            .map(|&(q, rw, cw)| (q.q4.as_ref().unwrap(), rw, cw))
            .collect();
        return q4::apply_regions_q4_token_cols(&q4_regs, rows, total_cols, token_ranges, s_compact, n);
    }
    let mut tok_lens: Vec<usize> = Vec::with_capacity(n);
    let mut total_in = 0usize;
    for ranges in token_ranges {
        let len: usize = ranges.iter().map(|[a, b]| b - a).sum();
        tok_lens.push(len);
        total_in += len;
    }
    ensure!(s_compact.len() == total_in, "apply_regions_token_cols: compact share size mismatch");
    let mut out = vec![0u64; n * rows];
    let mut in_off = 0usize;
    for (t, ranges) in token_ranges.iter().enumerate() {
        let len = tok_lens[t];
        if len > 0 {
            let y = apply_regions_cols(
                regions,
                rows,
                total_cols,
                ranges,
                &s_compact[in_off..in_off + len],
                1,
            )?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&y);
            in_off += len;
        }
    }
    Ok(out)
}

impl QMatrix {
    fn apply16_packed_multi(&self, packed: &[i16], s: &[u64], n: usize) -> Vec<u64> {
        let mask = (1u64 << L2_BITS) - 1;
        let tile = (tile16().min(SEG16) / 8 * 8).max(8);
        let segs: Vec<(usize, usize)> = (0..self.cols.div_ceil(tile).max(1))
            .map(|i| (i * tile, ((i + 1) * tile).min(self.cols)))
            .collect();
        let limbs: Vec<Vec<[Vec<f64>; 2]>> = segs
            .iter()
            .map(|&(c0, c1)| {
                (0..n)
                    .map(|t| {
                        let row = &s[t * self.cols + c0..t * self.cols + c1];
                        [
                            row.iter().map(|v| (v & mask) as f64).collect(),
                            row.iter().map(|v| (v >> L2_BITS) as f64).collect(),
                        ]
                    })
                    .collect()
            })
            .collect();
        use rayon::prelude::*;
        let cb_total = self.cols / 8;
        let block = 64usize;
        let parts: Vec<(usize, usize, Vec<u64>)> = (0..self.rows.div_ceil(block))
            .into_par_iter()
            .map(|bi| {
                let (r0, r1) = (bi * block, ((bi + 1) * block).min(self.rows));
                let nr = r1 - r0;
                let mut rowsv = vec![0u64; nr * n];
                for (si, &(c0, c1)) in segs.iter().enumerate() {
                    let cb0 = c0 / 8;
                    let sl = &limbs[si];
                    let full_in_block = nr / 4;
                    for rb_rel in 0..full_in_block {
                        let rb = (r0 / 4) + rb_rel;
                        let off = (rb * cb_total + cb0) * 32;
                        let panels = &packed[off..];
                        for t in 0..n {
                            let sums = row_dot16_1x4_packed(panels, &sl[t][0], &sl[t][1]);
                            for rr in 0..4 {
                                let v = &mut rowsv[(rb_rel * 4 + rr) * n + t];
                                *v = add(*v, combine_limbs31(sums[rr][0], sums[rr][1]));
                            }
                        }
                    }
                    // Tail rows (`rows % 4`, 0..3) are stored verbatim in row-major order at the end.
                    for ri in (full_in_block * 4)..nr {
                        let r = r0 + ri;
                        let w = &packed[r * self.cols + c0..r * self.cols + c1];
                        for t in 0..n {
                            let [s] = row_dot16_n::<1>(w, [&sl[t]]);
                            let v = &mut rowsv[ri * n + t];
                            *v = add(*v, combine_limbs31(s[0], s[1]));
                        }
                    }
                }
                (r0, nr, rowsv)
            })
            .collect();
        let mut out = vec![0u64; n * self.rows];
        for (r0, nr, rowsv) in parts {
            for i in 0..nr {
                let row = &rowsv[i * n..(i + 1) * n];
                for (t, &v) in row.iter().enumerate() {
                    out[t * self.rows + r0 + i] = v;
                }
            }
        }
        out
    }

    /// 16-bit path: 2 limbs of 31 bits, chunked exact accumulation. The i64 accumulators are
    /// exact for up to 2^16 columns, so wider rows (MoE dense views: 100k–530k columns) are
    /// processed in column segments of 2^16 whose results are added mod p.
    fn apply16(&self, s: &[u64], n: usize) -> Result<Vec<u64>> {
        if let Some(packed) = self.w16.packed4x8_slice() {
            if n == 1 {
                let mask = (1u64 << L2_BITS) - 1;
                let lo: Vec<f64> = s.iter().map(|&v| (v & mask) as f64).collect();
                let hi: Vec<f64> = s.iter().map(|&v| (v >> L2_BITS) as f64).collect();
                use rayon::prelude::*;
                let mut out = vec![0u64; self.rows];
                out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
                    apply16_row_block_n1(self, bi * 64, chunk, &lo, &hi);
                });
                return Ok(out);
            }
            return Ok(self.apply16_packed_multi(packed, s, n));
        }
        let mask = (1u64 << L2_BITS) - 1;
        // Column tiles: exactness needs <= 2^16 columns per segment; cache blocking wants far
        // fewer, so one tile's limbs for a token group stay in L2 while the block's rows reuse
        // them (MoE down projections are ~100k-530k columns: whole-row limbs were MBs per row).
        let tile = tile16().min(SEG16);
        let segs: Vec<(usize, usize)> = (0..self.cols.div_ceil(tile).max(1)).map(|i| (i * tile, ((i + 1) * tile).min(self.cols))).collect();
        // limbs[segment][token]
        let limbs: Vec<Vec<[Vec<f64>; 2]>> = segs
            .iter()
            .map(|&(c0, c1)| {
                (0..n)
                    .map(|t| {
                        let row = &s[t * self.cols + c0..t * self.cols + c1];
                        [row.iter().map(|v| (v & mask) as f64).collect(), row.iter().map(|v| (v >> L2_BITS) as f64).collect()]
                    })
                    .collect()
            })
            .collect();
        use rayon::prelude::*;
        let block = 64usize;
        let w16 = &*self.w16;
        if n == 1 {
            // Single-token decode fast path: zero intermediate heap allocations and 4-row
            // register blocking (`row_dot16_1x4`) so input limbs are loaded once per 4 rows.
            let mut out = vec![0u64; self.rows];
            out.par_chunks_mut(block).enumerate().for_each(|(bi, chunk)| {
                let r0 = bi * block;
                let nr = chunk.len();
                for (si, &(c0, c1)) in segs.iter().enumerate() {
                    let l0 = &limbs[si][0];
                    let mut ri = 0usize;
                    while ri + 4 <= nr {
                        let r = r0 + ri;
                        let sums = row_dot16_1x4(
                            [
                                &w16[r * self.cols + c0..r * self.cols + c1],
                                &w16[(r + 1) * self.cols + c0..(r + 1) * self.cols + c1],
                                &w16[(r + 2) * self.cols + c0..(r + 2) * self.cols + c1],
                                &w16[(r + 3) * self.cols + c0..(r + 3) * self.cols + c1],
                            ],
                            l0,
                        );
                        for k in 0..4 {
                            chunk[ri + k] = add(chunk[ri + k], combine_limbs31(sums[k][0], sums[k][1]));
                        }
                        ri += 4;
                    }
                    while ri < nr {
                        let r = r0 + ri;
                        let w = &w16[r * self.cols + c0..r * self.cols + c1];
                        let [s] = row_dot16_n::<1>(w, [l0]);
                        chunk[ri] = add(chunk[ri], combine_limbs31(s[0], s[1]));
                        ri += 1;
                    }
                }
            });
            return Ok(out);
        }
        let parts: Vec<(usize, usize, Vec<u64>)> = (0..self.rows.div_ceil(block))
            .into_par_iter()
            .map(|bi| {
                let (r0, r1) = (bi * block, ((bi + 1) * block).min(self.rows));
                let nr = r1 - r0;
                // Flat [nr * n] buffer per block: 1 allocation instead of nr heap Vecs.
                let mut rowsv = vec![0u64; nr * n];
                for (si, &(c0, c1)) in segs.iter().enumerate() {
                    let limbs = &limbs[si];
                    let mut t = 0;
                    #[cfg(target_arch = "x86_64")]
                    let use_avx512 = has_avx512();
                    while t + 4 <= n {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx512 {
                            let mut r = r0;
                            while r + 2 <= r1 {
                                let sums = unsafe {
                                    row_dot16_2r4t_avx512(
                                        [
                                            &w16[r * self.cols + c0..r * self.cols + c1],
                                            &w16[(r + 1) * self.cols + c0..(r + 1) * self.cols + c1],
                                        ],
                                        [&limbs[t], &limbs[t + 1], &limbs[t + 2], &limbs[t + 3]],
                                    )
                                };
                                for rr in 0..2 {
                                    let base = (r + rr - r0) * n + t;
                                    for tt in 0..4 {
                                        let v = &mut rowsv[base + tt];
                                        *v = add(*v, combine_limbs31(sums[rr][tt][0], sums[rr][tt][1]));
                                    }
                                }
                                r += 2;
                            }
                            if r < r1 {
                                let w = &w16[r * self.cols + c0..r * self.cols + c1];
                                let sums = row_dot16_2x4(w, [&limbs[t], &limbs[t + 1], &limbs[t + 2], &limbs[t + 3]]);
                                let base = (r - r0) * n + t;
                                for tt in 0..4 {
                                    let v = &mut rowsv[base + tt];
                                    *v = add(*v, combine_limbs31(sums[tt][0], sums[tt][1]));
                                }
                            }
                            t += 4;
                            continue;
                        }
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                        {
                            // 2-row × 2-token register blocking (twice for 4 tokens): 0.75 L1 loads/FMA
                            // vs 1.125 for 1×4, zero YMM register spills!
                            for dt in [0usize, 2usize] {
                                let mut r = r0;
                                while r + 2 <= r1 {
                                    let sums = row_dot16_2r2t(
                                        [
                                            &w16[r * self.cols + c0..r * self.cols + c1],
                                            &w16[(r + 1) * self.cols + c0..(r + 1) * self.cols + c1],
                                        ],
                                        [&limbs[t + dt], &limbs[t + dt + 1]],
                                    );
                                    for rr in 0..2 {
                                        let base = (r + rr - r0) * n + t + dt;
                                        for tt in 0..2 {
                                            let v = &mut rowsv[base + tt];
                                            *v = add(*v, combine_limbs31(sums[rr][tt][0], sums[rr][tt][1]));
                                        }
                                    }
                                    r += 2;
                                }
                                if r < r1 {
                                    let w = &w16[r * self.cols + c0..r * self.cols + c1];
                                    let sums = row_dot16_2(w, &limbs[t + dt], Some(&limbs[t + dt + 1]));
                                    let base = (r - r0) * n + t + dt;
                                    for tt in 0..2 {
                                        let v = &mut rowsv[base + tt];
                                        *v = add(*v, combine_limbs31(sums[tt][0], sums[tt][1]));
                                    }
                                }
                            }
                            t += 4;
                            continue;
                        }
                        #[allow(unreachable_code)]
                        {
                            for r in r0..r1 {
                                let w = &w16[r * self.cols + c0..r * self.cols + c1];
                                let sums = row_dot16_2x4(w, [&limbs[t], &limbs[t + 1], &limbs[t + 2], &limbs[t + 3]]);
                                let base = (r - r0) * n + t;
                                for tt in 0..4 {
                                    let v = &mut rowsv[base + tt];
                                    *v = add(*v, combine_limbs31(sums[tt][0], sums[tt][1]));
                                }
                            }
                            t += 4;
                        }
                    }
                    while t < n {
                        let tn = (n - t).min(2);
                        for r in r0..r1 {
                            let w = &w16[r * self.cols + c0..r * self.cols + c1];
                            let sums = row_dot16_2(w, &limbs[t], if tn == 2 { Some(&limbs[t + 1]) } else { None });
                            let base = (r - r0) * n + t;
                            for tt in 0..tn {
                                let v = &mut rowsv[base + tt];
                                *v = add(*v, combine_limbs31(sums[tt][0], sums[tt][1]));
                            }
                        }
                        t += tn;
                    }
                }
                (r0, nr, rowsv)
            })
            .collect();
        let mut out = vec![0u64; n * self.rows];
        for (r0, nr, rowsv) in parts {
            for i in 0..nr {
                let row = &rowsv[i * n..(i + 1) * n];
                for (t, &v) in row.iter().enumerate() {
                    out[t * self.rows + r0 + i] = v;
                }
            }
        }
        Ok(out)
    }

    /// Exact CPU result of the 16-bit per-row kernel (reference for accelerators).
    pub fn apply16_cpu(&self, s: &[u64], n: usize) -> Result<Vec<u64>> {
        ensure!(self.row_frac.is_some() && s.len() == n * self.cols, "apply16_cpu: 16-bit matrix and share size");
        self.apply16(s, n)
    }

    /// Drop any device copy (call after mutating `w16` in place).
    pub fn invalidate_accel(&mut self) {
        self.accel = AccelSlot::default();
    }

    /// y = W s (mod p) for a batch of shares `s` [n][cols] (field elements).
    pub fn apply(&self, s: &[u64], n: usize) -> Result<Vec<u64>> {
        ensure!(s.len() == n * self.cols, "share size");
        if let Some(ref q4m) = self.q4 {
            return q4m.apply(s, n);
        }
        if self.row_frac.is_some() && std::env::var_os("LATENT0_SS_3LIMB").is_none() {
            // accelerators implement the single-segment contract only
            if let Some(a) = ACCEL.get().filter(|_| self.cols <= SEG16) {
                if let Some(r) = a.apply16(self, s, n) {
                    return r;
                }
            }
            return self.apply16(s, n);
        }
        let mask = (1u64 << LIMB_BITS) - 1;
        // limbs[t][j][c]
        let limbs: Vec<[Vec<f64>; LIMBS]> = (0..n)
            .map(|t| {
                let row = &s[t * self.cols..(t + 1) * self.cols];
                std::array::from_fn(|j| {
                    row.iter()
                        .map(|v| ((v >> (LIMB_BITS * j as u32)) & mask) as f64)
                        .collect()
                })
            })
            .collect();
        let mut out = vec![0u64; n * self.rows];
        use rayon::prelude::*;
        let block = 16usize;
        let parts: Vec<(usize, Vec<Vec<u64>>)> = (0..self.rows.div_ceil(block))
            .into_par_iter()
            .map(|bi| {
                let (r0, r1) = (bi * block, ((bi + 1) * block).min(self.rows));
                let mut rowsv = vec![vec![0u64; n]; r1 - r0];
                let mut t = 0;
                while t < n {
                    let tn = (n - t).min(2);
                    let l0 = &limbs[t];
                    for r in r0..r1 {
                        let sums = if self.row_frac.is_some() {
                            let w = &self.w16[r * self.cols..(r + 1) * self.cols];
                            if tn == 2 {
                                row_dot(w, l0, &limbs[t + 1])
                            } else {
                                [row_dot1(w, l0), [0.0; LIMBS]]
                            }
                        } else {
                            let w = &self.w[r * self.cols..(r + 1) * self.cols];
                            if tn == 2 {
                                row_dot(w, l0, &limbs[t + 1])
                            } else {
                                [row_dot1(w, l0), [0.0; LIMBS]]
                            }
                        };
                        for tt in 0..tn {
                            let s3 = sums[tt];
                            let mut v = reduce_i128(s3[0] as i64 as i128);
                            v = add(v, reduce_i128((s3[1] as i64 as i128) << LIMB_BITS));
                            v = add(v, reduce_i128((s3[2] as i64 as i128) << (2 * LIMB_BITS)));
                            rowsv[r - r0][t + tt] = v;
                        }
                    }
                    t += tn;
                }
                (r0, rowsv)
            })
            .collect();
        for (r0, rowsv) in parts {
            for (i, vals) in rowsv.into_iter().enumerate() {
                for (t, v) in vals.into_iter().enumerate() {
                    out[t * self.rows + r0 + i] = v;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use latent0_field::reduce_i128;

    /// Verify `Packed4x8` cache-line prepacking and `apply_regions16` (row-split & col-split)
    /// are bit-identical to row-major `apply16` and `rt_mul_batch`.
    #[test]
    fn packed4x8_and_apply_regions16_are_bit_exact() {
        let (rows, cols) = (128usize, 256usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| (((i * 7919) % 401) as f32 - 200.0) / 137.0).collect();
        let raw = QMatrix::new_rows16(&w, rows, cols).unwrap();
        let mut packed = QMatrix::new_rows16(&w, rows, cols).unwrap();
        assert!(packed.pack4x8());
        assert!(packed.w16.is_packed4x8());
        for r in [0, 3, 4, 17, 127] {
            for c in [0, 7, 8, 99, 255] {
                assert_eq!(raw.get(r, c), packed.get(r, c));
            }
        }
        let s1: Vec<u64> = (0..cols).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
        let s4: Vec<u64> = (0..4 * cols).map(|i| (i as u64).wrapping_mul(0x517CC1B727220A95) % P).collect();
        let ref1 = raw.apply(&s1, 1).unwrap();
        let ref4 = raw.apply(&s4, 4).unwrap();
        assert_eq!(packed.apply(&s1, 1).unwrap(), ref1);
        assert_eq!(packed.apply(&s4, 4).unwrap(), ref4);
        // rt_mul_batch exactness
        let rvec: Vec<u64> = (0..rows).map(|i| (i as u64).wrapping_mul(123456789) % P).collect();
        assert_eq!(packed.rt_mul_batch(&[&rvec]), raw.rt_mul_batch(&[&rvec]));
        // Row-split regions (2 shards of 64 rows each)
        let mut top = QMatrix::new_rows16(&w[..64 * cols], 64, cols).unwrap();
        let mut bot = QMatrix::new_rows16(&w[64 * cols..], 64, cols).unwrap();
        assert!(top.pack4x8() && bot.pack4x8());
        let got_row_split = apply_regions16(
            &[(&top, [0, 64], [0, cols]), (&bot, [64, 128], [0, cols])],
            rows,
            cols,
            &s1,
            1,
        )
        .unwrap();
        assert_eq!(got_row_split, ref1);
        // Column-split regions (2 shards of 128 cols each)
        let raw_ref = &raw;
        let mut ql = QMatrix { rows, cols: 128, frac: raw.frac, w: Vec::new(), w16: W16::Owned((0..rows).flat_map(|r| (0..128).map(move |c| raw_ref.get(r, c) as i16)).collect()), q4: None, row_frac: raw.row_frac.clone(), align_delta: None, accel: Default::default() };
        let mut qr = QMatrix { rows, cols: 128, frac: raw.frac, w: Vec::new(), w16: W16::Owned((0..rows).flat_map(|r| (128..256).map(move |c| raw_ref.get(r, c) as i16)).collect()), q4: None, row_frac: raw.row_frac.clone(), align_delta: None, accel: Default::default() };
        assert!(ql.pack4x8() && qr.pack4x8());
        let got_col_split = apply_regions16(
            &[(&ql, [0, rows], [0, 128]), (&qr, [0, rows], [128, 256])],
            rows,
            cols,
            &s1,
            1,
        )
        .unwrap();
        assert_eq!(got_col_split, ref1);

        // Non-multiple-of-4 row counts (matching real Qwen2.5-7B / Qwen3-30B-A3B shards like 29, 85, 442, 2339)
        for &(r_odd, c_odd) in &[(29usize, 128usize), (85, 256), (131, 128)] {
            let wo: Vec<f32> = (0..r_odd * c_odd).map(|i| (((i * 6151) % 389) as f32 - 194.0) / 113.0).collect();
            let raw_o = QMatrix::new_rows16(&wo, r_odd, c_odd).unwrap();
            let mut pk_o = QMatrix::new_rows16(&wo, r_odd, c_odd).unwrap();
            assert!(pk_o.pack4x8());
            assert!(pk_o.w16.is_packed4x8());
            for r in [0, 3, 4, r_odd - 4, r_odd - 3, r_odd - 2, r_odd - 1] {
                for c in [0, 7, 8, c_odd - 1] {
                    assert_eq!(raw_o.get(r, c), pk_o.get(r, c), "get mismatch at ({r},{c}) for ({r_odd},{c_odd})");
                }
            }
            let so1: Vec<u64> = (0..c_odd).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let so3: Vec<u64> = (0..3 * c_odd).map(|i| (i as u64).wrapping_mul(0x517CC1B727220A95) % P).collect();
            let refo1 = raw_o.apply(&so1, 1).unwrap();
            let refo3 = raw_o.apply(&so3, 3).unwrap();
            assert_eq!(pk_o.apply(&so1, 1).unwrap(), refo1);
            assert_eq!(pk_o.apply(&so3, 3).unwrap(), refo3);
            let rvo: Vec<u64> = (0..r_odd).map(|i| (i as u64).wrapping_mul(987654321) % P).collect();
            assert_eq!(pk_o.rt_mul_batch(&[&rvo]), raw_o.rt_mul_batch(&[&rvo]));
            // Row-split & col-split with odd row count across n=1 and multi-token n=5 (speculative batch!)
            let so5: Vec<u64> = (0..5 * c_odd).map(|i| (i as u64).wrapping_mul(0x369DEA0F31A53F85) % P).collect();
            let refo5 = raw_o.apply(&so5, 5).unwrap();
            assert_eq!(pk_o.apply(&so5, 5).unwrap(), refo5);
            let split_r = (r_odd / 2).max(5);
            let mut sa = QMatrix::new_rows16(&wo[..split_r * c_odd], split_r, c_odd).unwrap();
            let mut sb = QMatrix::new_rows16(&wo[split_r * c_odd..], r_odd - split_r, c_odd).unwrap();
            assert!(sa.pack4x8() && sb.pack4x8());
            assert_eq!(
                apply_regions16(&[(&sa, [0, split_r], [0, c_odd]), (&sb, [split_r, r_odd], [0, c_odd])], r_odd, c_odd, &so1, 1).unwrap(),
                refo1
            );
            assert_eq!(
                apply_regions16(&[(&sa, [0, split_r], [0, c_odd]), (&sb, [split_r, r_odd], [0, c_odd])], r_odd, c_odd, &so5, 5).unwrap(),
                refo5
            );
            // Col-split with odd row count
            let raw_o_ref = &raw_o;
            let half_c = c_odd / 2;
            let mut ca = QMatrix { rows: r_odd, cols: half_c, frac: raw_o.frac, w: Vec::new(), w16: W16::Owned((0..r_odd).flat_map(|r| (0..half_c).map(move |c| raw_o_ref.get(r, c) as i16)).collect()), q4: None, row_frac: raw_o.row_frac.clone(), align_delta: None, accel: Default::default() };
            let mut cb = QMatrix { rows: r_odd, cols: c_odd - half_c, frac: raw_o.frac, w: Vec::new(), w16: W16::Owned((0..r_odd).flat_map(|r| (half_c..c_odd).map(move |c| raw_o_ref.get(r, c) as i16)).collect()), q4: None, row_frac: raw_o.row_frac.clone(), align_delta: None, accel: Default::default() };
            assert!(ca.pack4x8() && cb.pack4x8());
            assert_eq!(
                apply_regions16(&[(&ca, [0, r_odd], [0, half_c]), (&cb, [0, r_odd], [half_c, c_odd])], r_odd, c_odd, &so1, 1).unwrap(),
                refo1
            );
            assert_eq!(
                apply_regions16(&[(&ca, [0, r_odd], [0, half_c]), (&cb, [0, r_odd], [half_c, c_odd])], r_odd, c_odd, &so5, 5).unwrap(),
                refo5
            );
        }
    }

    #[test]
    fn shared_w16_weights_compute_exactly_like_owned_ones() {
        let w: Vec<f32> = (0..64 * 48).map(|i| ((i * 7919) % 211) as f32 / 97.0 - 1.0).collect();
        let owned = QMatrix::new_rows16(&w, 64, 48).unwrap();
        let mut bytes = vec![0u8; 6]; // odd header, then the i16 data at an even offset
        for v in owned.w16.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let src: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> = std::sync::Arc::new(bytes);
        let shared = QMatrix {
            rows: 64,
            cols: 48,
            frac: owned.frac,
            w: Vec::new(),
            // SAFETY: a Vec<u8> behind an Arc is immutable and never moves
            w16: unsafe { W16::shared(src.clone(), 6, 64 * 48) }.unwrap(),
            q4: None,
            row_frac: owned.row_frac.clone(),
            align_delta: owned.align_delta,
            accel: Default::default(),
        };
        assert!(shared.w16.is_shared());
        let s: Vec<u64> = (0..48 * 5).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
        assert_eq!(owned.apply(&s, 5).unwrap(), shared.apply(&s, 5).unwrap());
        assert!(unsafe { W16::shared(src.clone(), 7, 10) }.map(|w| !w.is_shared()).unwrap(), "unaligned falls back to a copy");
        assert!(unsafe { W16::shared(src.clone(), 6, 64 * 48 + 1) }.is_err());
        assert!(unsafe { W16::shared(src, 0, usize::MAX / 2 + 1) }.is_err(), "length overflow is rejected");
        // mutation copies, never writes through to the shared bytes
        let mut m = shared;
        m.w16[0] = m.w16[0].wrapping_add(1);
        assert!(!m.w16.is_shared());
    }

    #[test]
    fn quantized_matrix_application_matches_integer_reference() {
        let matrix = QMatrix::new(&[1.0, -2.0, 0.5, 3.0], 2, 2).unwrap();
        let input = [7, P - 2];
        let actual = matrix.apply(&input, 1).unwrap();
        let expected: Vec<u64> = (0..matrix.rows)
            .map(|r| {
                reduce_i128(
                    matrix.get(r, 0) as i128 * input[0] as i128
                        + matrix.get(r, 1) as i128 * input[1] as i128,
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn limb_reductions_match_i128_reference() {
        let edge = [0i64, 1, -1, P as i64, -(P as i64), P as i64 - 1, P as i64 + 1, i64::MAX, i64::MIN, i64::MIN + 1, 1 << 57, -(1 << 57)];
        for &x in &edge {
            assert_eq!(red_i64(x), reduce_i128(x as i128), "red_i64({x})");
            for &y in &edge {
                if y.unsigned_abs() < 1 << 60 {
                    assert_eq!(combine_limbs31(x, y), reduce_i128(x as i128 + ((y as i128) << L2_BITS)), "combine({x}, {y})");
                }
            }
        }
    }

    /// The 16-bit two-limb kernel must be exact for the whole i16 weight range, shares up
    /// to p-1, every batch-size path (x4 blocks, pairs, singles) and ragged column counts.
    #[test]
    fn rows16_kernel_is_exact_at_the_extremes() {
        let mut state = 0x243F_6A88_85A3_08D3u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // beyond 2^16 columns the kernel works in segments (MoE dense views are 100k–530k wide)
        for (rows, cols) in [(5, 3), (17, 64), (9, 65), (33, 576), (7, 1536), (3, 1601), (2, 65536), (3, 65537), (2, 200_003)] {
            let mut w16: Vec<i16> = (0..rows * cols).map(|_| next() as i16).collect();
            // worst cases: every weight at an extreme of the i16 range
            for c in 0..cols {
                w16[c] = i16::MIN;
                w16[cols + c] = i16::MAX;
            }
            let q = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: w16.into(),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            for n in 1..=9 {
                let mut s: Vec<u64> = (0..n * cols).map(|_| (next() >> 3) % P).collect();
                for v in s.iter_mut().take(cols) {
                    *v = P - 1;
                }
                let actual = q.apply(&s, n).unwrap();
                for t in 0..n {
                    for r in 0..rows {
                        let expected = reduce_i128(
                            (0..cols)
                                .map(|c| q.get(r, c) as i128 * s[t * cols + c] as i128)
                                .sum(),
                        );
                        assert_eq!(actual[t * rows + r], expected, "rows {rows} cols {cols} n {n} t {t} r {r}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_apply16_7b_shapes() {
        let mut state = 0x243F_6A88_85A3_08D3u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &(name, rows, cols) in &[
            ("7B-gate/up (18944x3584)", 18944usize, 3584usize),
            ("7B-down    (3584x18944)", 3584usize, 18944usize),
            ("7B-qkv     (4608x3584) ", 4608usize, 3584usize),
        ] {
            let w16: Vec<i16> = (0..rows * cols).map(|_| next() as i16).collect();
            let q = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: w16.into(),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            let bytes = (rows * cols * 2) as f64;
            for &n in &[1usize, 4] {
                let s: Vec<u64> = (0..n * cols).map(|_| (next() >> 3) % P).collect();
                let _ = q.apply16_cpu(&s, n).unwrap(); // warmup
                let iters = if n == 1 { 5 } else { 3 };
                let t0 = std::time::Instant::now();
                let mut chk = 0u64;
                for _ in 0..iters {
                    let y = q.apply16_cpu(&s, n).unwrap();
                    chk ^= y[0];
                }
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                let gbps = bytes / dt / 1e9;
                println!(
                    "{name} n={n}: {:6.2} ms | {:5.2} GB/s | {:.2} ms/tok (chk={chk:x})",
                    dt * 1e3,
                    gbps,
                    dt * 1e3 / n as f64
                );
            }
        }
    }
}
