//! Native packed INT4 grouped quantization (`q4_g32`) and exact pure-integer SIMD kernels
//! over the Mersenne prime field `F_P` (`P = 2^61 - 1`).
//!
//! Representation (exact integer linearity over `F_P`):
//! - Each row `r` has a power-of-two scale `2^{-f_r}` (`row_frac[r]`, identical to `i16`).
//! - Columns are grouped into blocks of `Q4_GROUP_SIZE = 32` weights (`n_groups = cols.div_ceil(32)`).
//!   Matches `llama.cpp Q4_0` block granularity AND maps 1-to-1 onto a 64-byte CPU cache line
//!   (`4 rows × 16 bytes = 64 B`) in `Packed4x32`.
//! - Each group `(r, g)` has an exact integer scale `m_{r,g} in [0, 4095]` (`u16`) and signed
//!   4-bit weights `q_{r,g,k} in [-8, +7]` (stored offset-binary as `u = q + 8 in [0, 15]`).
//! - Effective exact integer weight matrix: `W_eff[r, 32*g + k] = m_{r,g} * q_{r,g,k}`.
//! - Exact magnitude bound: `|W_eff[r, c]| <= 4095 * 8 = 32760 < 2^15` (identical `wbits = 15`
//!   headroom to `i16`, preserving Shamir sharing, compact replies, and Freivalds soundness).
//!
//! Pure-integer 5-limb base-`2^12` AVX-512 VNNI (`vpdpwssd`) / AVX2 (`vpmaddwd`) arithmetic:
//! - Each field share `s in [0, P)` is mapped to signed `x = to_signed(s) in [-(2^60-1), 2^60-1]`
//!   and decomposed into 5 exact 12-bit `i16` limbs in base `2^12`:
//!     `x = a0 + 2^12*a1 + 2^24*a2 + 2^36*a3 + 2^48*a4`
//!     with `a0..a3 in [0, 4095]` and `a4 in [-4096, 4095]`.
//! - Each 32-weight group unpacks to `w_eff = m_{r,g} * q` (`i16`, `|w_eff| <= 32760`) in ONE
//!   `vpmullw` instruction, then accumulates directly into `i32` via `_mm512_dpwssd_epi32`
//!   (32 MACs/instruction, zero `f64`, zero `vcvtdq2pd`, zero `vextracti64x4` inside the loop!):
//!   - Pairwise `i32` sum per group: `|w_eff[2k]*a[2k] + w_eff[2k+1]*a[2k+1]| <= 2 * 32760 * 4096 = 268,369,920`.
//!   - Over **8 consecutive groups (256 columns)** on AVX-512:
//!     `8 * 268,369,920 = 2,146,959,360 <= 2,147,483,647 = i32::MAX` (100% exact, zero overflow!).
//!   - Over **4 consecutive groups (128 columns)** on AVX2 (lo+hi combined):
//!     `4 * 2 * 268,369,920 = 2,146,959,360 <= i32::MAX` (100% exact, zero overflow!).
//! - Flushed to `i64` only once per 8 groups (256 cols) / 4 groups (128 cols), then reduced via
//!   `reduce_i128(R0 + (R1<<12) + (R2<<24) + (R3<<36) + (R4<<48))`, bit-identical to
//!   `sum_c W_eff[r, c] * s[c] mod P`.

use anyhow::{Result, ensure};
use latent0_field::{add, reduce_i128, to_signed};
use std::ops::Deref;
use std::sync::Arc;

pub const Q4_GROUP_SIZE: usize = 32;
pub const Q4_MAX_SCALE: u16 = 4095; // 4095 * 8 = 32760 < 2^15
pub const Q4_MIN_Q: i8 = -8;
pub const Q4_MAX_Q: i8 = 7;
pub const Q4_NIBBLE_BIAS: i8 = 8;

/// Read-only byte buffer for `Packed4x32` panels: either heap-owned (`Vec<u8>`) or zero-copy
/// borrowed from a read-only `Arc` backing store (such as a verified `memmap2::Mmap` `.p4x32`
/// disk cache file). Mirrors `W16::Shared`.
pub enum Q4BufU8 {
    Owned(Vec<u8>),
    Mapped {
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        ptr: *const u8,
        len: usize,
    },
}

// SAFETY: `Mapped` points into immutable memory kept alive by `owner`.
unsafe impl Send for Q4BufU8 {}
unsafe impl Sync for Q4BufU8 {}

impl Q4BufU8 {
    /// # Safety
    /// `owner.as_ref()` must return stable, immutable memory for as long as `owner` lives.
    pub unsafe fn mapped(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
        len: usize,
    ) -> Result<Self> {
        let b = (*owner).as_ref();
        ensure!(
            offset.checked_add(len).is_some_and(|e| e <= b.len()),
            "Q4BufU8 mapped range out of bounds"
        );
        let ptr = b[offset..].as_ptr();
        Ok(Self::Mapped { owner, ptr, len })
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    pub fn make_mut(&mut self) -> &mut [u8] {
        if let Self::Mapped { .. } = self {
            let owned = self.deref().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v.as_mut_slice(),
            Self::Mapped { .. } => unreachable!(),
        }
    }
}

impl Default for Q4BufU8 {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl From<Vec<u8>> for Q4BufU8 {
    fn from(v: Vec<u8>) -> Self {
        Self::Owned(v)
    }
}

impl Deref for Q4BufU8 {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: bounds and lifetime guaranteed by constructor + `owner`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }
}

/// Read-only `u16` buffer for `Packed4x32` group scales: owned or zero-copy `Mapped` (little-endian,
/// alignment checked at construction; falls back to owned copy if unaligned or big-endian).
pub enum Q4BufU16 {
    Owned(Vec<u16>),
    Mapped {
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        ptr: *const u16,
        len: usize,
    },
}

// SAFETY: `Mapped` points into immutable aligned `u16` memory kept alive by `owner`.
unsafe impl Send for Q4BufU16 {}
unsafe impl Sync for Q4BufU16 {}

impl Q4BufU16 {
    /// # Safety
    /// `owner.as_ref()` must return stable, immutable memory for as long as `owner` lives.
    pub unsafe fn mapped(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
        len: usize,
    ) -> Result<Self> {
        let b = (*owner).as_ref();
        let nbytes = len.checked_mul(2).ok_or_else(|| anyhow::anyhow!("Q4BufU16 length overflow"))?;
        ensure!(
            offset.checked_add(nbytes).is_some_and(|e| e <= b.len()),
            "Q4BufU16 mapped range out of bounds"
        );
        let ptr = b[offset..].as_ptr();
        if cfg!(target_endian = "little") && (ptr as usize).is_multiple_of(std::mem::align_of::<u16>()) {
            Ok(Self::Mapped {
                owner,
                ptr: ptr as *const u16,
                len,
            })
        } else {
            let v: Vec<u16> = b[offset..offset + nbytes]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(Self::Owned(v))
        }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    pub fn make_mut(&mut self) -> &mut [u16] {
        if let Self::Mapped { .. } = self {
            let owned = self.deref().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v.as_mut_slice(),
            Self::Mapped { .. } => unreachable!(),
        }
    }
}

impl Default for Q4BufU16 {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl From<Vec<u16>> for Q4BufU16 {
    fn from(v: Vec<u16>) -> Self {
        Self::Owned(v)
    }
}

impl Deref for Q4BufU16 {
    type Target = [u16];
    #[inline(always)]
    fn deref(&self) -> &[u16] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: bounds, alignment, and lifetime guaranteed by constructor + `owner`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }
}

/// Storage for packed 4-bit grouped weights (`q4_g32`).
pub enum Q4Storage {
    /// Canonical deterministic row-major layout:
    /// - `scales`: `rows * n_groups` `u16` values (`<= Q4_MAX_SCALE`).
    /// - `packed`: `rows * cols.div_ceil(2)` bytes; byte `j` of row `r` holds
    ///   `(q[2j] + 8) | ((q[2j+1] + 8) << 4)` (padded with `8` when `cols` is odd).
    RowMajor {
        scales: Vec<u16>,
        packed: Vec<u8>,
    },
    /// CPU cache-line prepacked layout (zero extra bytes of RAM vs `RowMajor`, and optionally
    /// zero-copy memory-mapped directly from a verified local `.p4x32` disk cache file):
    /// - Full 4-row bands (`rb in 0..rows/4`):
    ///   - `band_scales`: `[(rb * n_groups + g) * 4 + rr]` (`u16`).
    ///   - `band_panels`: for each full 32-col group `g in 0..(cols/32)`, 4 rows × 16 bytes = **64 B**
    ///     contiguous cache line. Each 16-byte row uses split-nibble order:
    ///     low nibble of byte `k` (`k in 0..16`) = weight `k`, high nibble = weight `k + 16` (+8 bias).
    ///   - `band_tail_cols`: row-major tail columns `[full_cols .. cols]` for `full_rows`
    ///     (empty whenever `cols % 32 == 0` — empty on all 135M/7B/30B/32B/72B/100B LLMs).
    /// - Tail rows (`r in full_rows..rows`, 0..3 rows): verbatim row-major scales + nibbles.
    Packed4x32 {
        band_scales: Q4BufU16,
        band_panels: Q4BufU8,
        band_tail_cols: Q4BufU8,
        tail_row_scales: Q4BufU16,
        tail_row_packed: Q4BufU8,
    },
}

pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub n_groups: usize,
    pub storage: Q4Storage,
}

#[inline]
pub fn q4_row_packed_bytes(cols: usize) -> usize {
    cols.div_ceil(2)
}

#[inline]
pub fn q4_region_payload_bytes(rows: usize, cols: usize) -> usize {
    let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
    rows * 4 + rows * n_groups * 2 + rows * q4_row_packed_bytes(cols)
}

/// Decompose field elements `s in [0, P)` into 5 signed base-`2^12` `i16` limbs:
/// `a0 + 2^12*a1 + 2^24*a2 + 2^36*a3 + 2^48*a4 == to_signed(s) == s (mod P)`,
/// with `a0..a3 in [0, 4095]` and `a4 in [-4096, 4095]`.
#[inline]
pub fn split_limbs_5x12(s: &[u64]) -> [Vec<i16>; 5] {
    let len = s.len();
    let mut a0 = Vec::with_capacity(len);
    let mut a1 = Vec::with_capacity(len);
    let mut a2 = Vec::with_capacity(len);
    let mut a3 = Vec::with_capacity(len);
    let mut a4 = Vec::with_capacity(len);
    for &v in s {
        let x = to_signed(v);
        a0.push((x & 0xFFF) as i16);
        let t1 = x >> 12;
        a1.push((t1 & 0xFFF) as i16);
        let t2 = t1 >> 12;
        a2.push((t2 & 0xFFF) as i16);
        let t3 = t2 >> 12;
        a3.push((t3 & 0xFFF) as i16);
        a4.push((t3 >> 12) as i16);
    }
    [a0, a1, a2, a3, a4]
}

#[inline(always)]
fn combine_limbs_5x12(r: [i64; 5]) -> u64 {
    let total = (r[0] as i128)
        + ((r[1] as i128) << 12)
        + ((r[2] as i128) << 24)
        + ((r[3] as i128) << 36)
        + ((r[4] as i128) << 48);
    reduce_i128(total)
}

#[inline(always)]
fn decode_nibble(byte: u8, high: bool) -> i8 {
    let u = if high { byte >> 4 } else { byte & 0x0F };
    (u as i8) - Q4_NIBBLE_BIAS
}

#[inline(always)]
fn encode_nibble_pair(q0: i8, q1: i8) -> u8 {
    let u0 = ((q0 + Q4_NIBBLE_BIAS) as u8) & 0x0F;
    let u1 = ((q1 + Q4_NIBBLE_BIAS) as u8) & 0x0F;
    u0 | (u1 << 4)
}

impl Q4Matrix {
    /// Quantize an FP32 row-major `[rows, cols]` matrix into exact grouped INT4 (`q4_g32`,
    /// `q in [-8, +7]`, `m in [0, 4095]`) using MSE-optimal per-group scale search.
    pub fn quantize_rows(w: &[f32], rows: usize, cols: usize) -> Result<(Self, Vec<i32>)> {
        ensure!(w.len() == rows * cols, "q4_g32: weight slice length mismatch");
        ensure!(cols <= 1 << 24, "cols too large");
        let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
        let rb = q4_row_packed_bytes(cols);

        use rayon::prelude::*;
        let mut scales = vec![0u16; rows * n_groups];
        let mut packed = vec![0u8; rows * rb];
        let mut rf = vec![0i32; rows];
        const ALPHAS: [f64; 6] = [1.0, 0.92, 0.85, 0.78, 0.72, 0.65];

        rf.par_iter_mut()
            .zip(scales.par_chunks_mut(n_groups))
            .zip(packed.par_chunks_mut(rb))
            .enumerate()
            .for_each(|(r, ((f_out, sc_row), pk_row))| {
                let row = &w[r * cols..(r + 1) * cols];
                let m_abs = row.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30) as f64;
                let mut f = 15 - m_abs.log2().ceil() as i32;
                while m_abs * 2f64.powi(f + 1) <= 32760.0 {
                    f += 1;
                }
                while m_abs * 2f64.powi(f) > 32760.0 {
                    f -= 1;
                }
                *f_out = f;
                let row_scale = 2f64.powi(f);
                let mut sv_buf = [0.0f64; Q4_GROUP_SIZE];

                for g in 0..n_groups {
                    let c0 = g * Q4_GROUP_SIZE;
                    let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                    let glen = c1 - c0;
                    let mut g_max = 0.0f64;
                    for k in 0..glen {
                        let sv = row[c0 + k] as f64 * row_scale;
                        sv_buf[k] = sv;
                        let a = sv.abs();
                        if a > g_max {
                            g_max = a;
                        }
                    }
                    let mut best_mg = 0u16;
                    let mut best_err = f64::INFINITY;
                    let mut last_mg = u16::MAX;
                    for &alpha in &ALPHAS {
                        let mut mg = (alpha * g_max / 7.0).round().clamp(0.0, Q4_MAX_SCALE as f64) as u16;
                        if mg == 0 && g_max >= 0.5 {
                            mg = 1;
                        }
                        if mg == last_mg {
                            continue;
                        }
                        last_mg = mg;
                        let inv_m = if mg > 0 { 1.0 / (mg as f64) } else { 0.0 };
                        let mf = mg as f64;
                        let mut err = 0.0f64;
                        for k in 0..glen {
                            let sv = sv_buf[k];
                            let q = if mg == 0 {
                                0.0
                            } else {
                                (sv * inv_m).round().clamp(Q4_MIN_Q as f64, Q4_MAX_Q as f64)
                            };
                            let d = sv - mf * q;
                            err += d * d;
                        }
                        if err < best_err {
                            best_err = err;
                            best_mg = mg;
                        }
                    }
                    sc_row[g] = best_mg;
                    let inv_m = if best_mg > 0 { 1.0 / (best_mg as f64) } else { 0.0 };
                    let mut k = 0usize;
                    while k < glen {
                        let q0 = if best_mg == 0 {
                            0i8
                        } else {
                            (sv_buf[k] * inv_m).round().clamp(Q4_MIN_Q as f64, Q4_MAX_Q as f64) as i8
                        };
                        let q1 = if k + 1 < glen {
                            if best_mg == 0 {
                                0i8
                            } else {
                                (sv_buf[k + 1] * inv_m).round().clamp(Q4_MIN_Q as f64, Q4_MAX_Q as f64) as i8
                            }
                        } else {
                            0i8
                        };
                        pk_row[(c0 + k) / 2] = encode_nibble_pair(q0, q1);
                        k += 2;
                    }
                }
            });

        Ok((
            Self {
                rows,
                cols,
                n_groups,
                storage: Q4Storage::RowMajor { scales, packed },
            },
            rf,
        ))
    }

    pub fn quantize_chunked(
        rows: usize,
        cols: usize,
        chunk: usize,
        mut rows_at: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<(Self, Vec<i32>)> {
        ensure!(cols <= 1 << 24, "cols too large");
        let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
        let rb = q4_row_packed_bytes(cols);
        let mut scales = Vec::with_capacity(rows * n_groups);
        let mut packed = Vec::with_capacity(rows * rb);
        let mut rf = Vec::with_capacity(rows);
        let mut r0 = 0usize;
        while r0 < rows {
            let nr = chunk.max(1).min(rows - r0);
            let part = rows_at(r0, nr)?;
            ensure!(part.len() == nr * cols, "q4 chunk has the wrong size");
            let (q, part_rf) = Self::quantize_rows(&part, nr, cols)?;
            match q.storage {
                Q4Storage::RowMajor { scales: s, packed: p } => {
                    scales.extend_from_slice(&s);
                    packed.extend_from_slice(&p);
                }
                _ => unreachable!(),
            }
            rf.extend_from_slice(&part_rf);
            r0 += nr;
        }
        Ok((
            Self {
                rows,
                cols,
                n_groups,
                storage: Q4Storage::RowMajor { scales, packed },
            },
            rf,
        ))
    }

    pub fn from_row_major_parts(rows: usize, cols: usize, scales: Vec<u16>, packed: Vec<u8>) -> Result<Self> {
        let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
        let rb = q4_row_packed_bytes(cols);
        ensure!(scales.len() == rows * n_groups, "q4_g32: group scales length mismatch");
        ensure!(packed.len() == rows * rb, "q4_g32: packed nibbles length mismatch");
        ensure!(
            scales.iter().all(|&m| m <= Q4_MAX_SCALE),
            "q4_g32: group scale exceeds Q4_MAX_SCALE ({Q4_MAX_SCALE})"
        );
        Ok(Self {
            rows,
            cols,
            n_groups,
            storage: Q4Storage::RowMajor { scales, packed },
        })
    }

    pub fn from_region_bytes(rows: usize, cols: usize, bytes: &[u8]) -> Result<(Self, Vec<i32>)> {
        let need = q4_region_payload_bytes(rows, cols);
        ensure!(bytes.len() >= need, "q4_g32: truncated region payload");
        let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
        let rb = q4_row_packed_bytes(cols);
        let mut pos = 0usize;
        let mut rf = Vec::with_capacity(rows);
        for _ in 0..rows {
            rf.push(i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut scales = Vec::with_capacity(rows * n_groups);
        for _ in 0..(rows * n_groups) {
            let m = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            ensure!(m <= Q4_MAX_SCALE, "q4_g32: malformed group scale {m} > {Q4_MAX_SCALE}");
            scales.push(m);
            pos += 2;
        }
        let packed = bytes[pos..pos + rows * rb].to_vec();
        Ok((
            Self {
                rows,
                cols,
                n_groups,
                storage: Q4Storage::RowMajor { scales, packed },
            },
            rf,
        ))
    }

    pub fn region_bytes(&self, rf: &[i32], rows: [usize; 2], cols: [usize; 2]) -> Result<Vec<u8>> {
        let (r0, r1, c0, c1) = (rows[0], rows[1], cols[0], cols[1]);
        ensure!(r0 < r1 && r1 <= self.rows && c0 < c1 && c1 <= self.cols, "q4 region out of bounds");
        ensure!(c0 % Q4_GROUP_SIZE == 0, "q4 column slice start ({c0}) must align to {Q4_GROUP_SIZE}");
        let nr = r1 - r0;
        let nc = c1 - c0;
        let g0 = c0 / Q4_GROUP_SIZE;
        let ng = nc.div_ceil(Q4_GROUP_SIZE);
        let rb_out = q4_row_packed_bytes(nc);
        let mut out = Vec::with_capacity(q4_region_payload_bytes(nr, nc));
        for r in r0..r1 {
            out.extend_from_slice(&rf[r].to_le_bytes());
        }
        match &self.storage {
            Q4Storage::RowMajor { scales, packed } => {
                for r in r0..r1 {
                    let sbase = r * self.n_groups + g0;
                    for g in 0..ng {
                        out.extend_from_slice(&scales[sbase + g].to_le_bytes());
                    }
                }
                let rb_src = q4_row_packed_bytes(self.cols);
                let byte_c0 = c0 / 2;
                for r in r0..r1 {
                    let row_src = &packed[r * rb_src..];
                    if c1 == self.cols || nc % 2 == 0 {
                        out.extend_from_slice(&row_src[byte_c0..byte_c0 + rb_out]);
                    } else {
                        out.extend_from_slice(&row_src[byte_c0..byte_c0 + rb_out - 1]);
                        let q_last = decode_nibble(row_src[byte_c0 + rb_out - 1], false);
                        out.push(encode_nibble_pair(q_last, 0));
                    }
                }
            }
            Q4Storage::Packed4x32 { .. } => {
                for r in r0..r1 {
                    for g in 0..ng {
                        out.extend_from_slice(&self.group_scale(r, g0 + g).to_le_bytes());
                    }
                }
                for r in r0..r1 {
                    let mut c = c0;
                    while c < c1 {
                        let q0 = self.get_q(r, c);
                        let q1 = if c + 1 < c1 { self.get_q(r, c + 1) } else { 0 };
                        out.push(encode_nibble_pair(q0, q1));
                        c += 2;
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn is_packed(&self) -> bool {
        matches!(self.storage, Q4Storage::Packed4x32 { .. })
    }

    pub fn pack4x32(&mut self) -> bool {
        if self.is_packed() {
            return true;
        }
        if self.rows < 4 || self.cols < 32 {
            return false;
        }
        let (scales, packed) = match &self.storage {
            Q4Storage::RowMajor { scales, packed } => (scales, packed),
            Q4Storage::Packed4x32 { .. } => return true,
        };
        let rows = self.rows;
        let cols = self.cols;
        let n_groups = self.n_groups;
        let n_bands = rows / 4;
        let full_rows = n_bands * 4;
        let n_full_groups = cols / 32;
        let full_cols = n_full_groups * 32;
        let tail_cols = cols - full_cols;
        let rb_src = q4_row_packed_bytes(cols);

        let mut band_scales = vec![0u16; n_bands * n_groups * 4];
        let mut band_panels = vec![0u8; n_bands * n_full_groups * 64];
        let tail_col_bytes = q4_row_packed_bytes(tail_cols);
        let mut band_tail_cols = vec![0u8; full_rows * tail_col_bytes];

        use rayon::prelude::*;
        band_scales
            .par_chunks_mut(n_groups * 4)
            .zip(band_panels.par_chunks_mut(n_full_groups * 64))
            .enumerate()
            .for_each(|(rb, (sc_dst, pan_dst))| {
                let r0 = rb * 4;
                for g in 0..n_groups {
                    for rr in 0..4 {
                        sc_dst[g * 4 + rr] = scales[(r0 + rr) * n_groups + g];
                    }
                }
                for g in 0..n_full_groups {
                    let c0 = g * 32;
                    let pan = &mut pan_dst[g * 64..(g + 1) * 64];
                    for rr in 0..4 {
                        let row_p = &packed[(r0 + rr) * rb_src..];
                        let dst16 = &mut pan[rr * 16..(rr + 1) * 16];
                        for k in 0..16 {
                            let ca = c0 + k;
                            let cb = c0 + k + 16;
                            let qa = decode_nibble(row_p[ca / 2], (ca & 1) == 1);
                            let qb = decode_nibble(row_p[cb / 2], (cb & 1) == 1);
                            dst16[k] = encode_nibble_pair(qa, qb);
                        }
                    }
                }
            });

        if tail_cols > 0 {
            for r in 0..full_rows {
                let row_p = &packed[r * rb_src..];
                let dst = &mut band_tail_cols[r * tail_col_bytes..(r + 1) * tail_col_bytes];
                let mut c = full_cols;
                while c < cols {
                    let q0 = decode_nibble(row_p[c / 2], (c & 1) == 1);
                    let q1 = if c + 1 < cols {
                        decode_nibble(row_p[(c + 1) / 2], ((c + 1) & 1) == 1)
                    } else {
                        0
                    };
                    dst[(c - full_cols) / 2] = encode_nibble_pair(q0, q1);
                    c += 2;
                }
            }
        }

        let tail_rows = rows - full_rows;
        let tail_row_scales = if tail_rows > 0 {
            scales[full_rows * n_groups..].to_vec()
        } else {
            Vec::new()
        };
        let tail_row_packed = if tail_rows > 0 {
            packed[full_rows * rb_src..].to_vec()
        } else {
            Vec::new()
        };

        self.storage = Q4Storage::Packed4x32 {
            band_scales: Q4BufU16::Owned(band_scales),
            band_panels: Q4BufU8::Owned(band_panels),
            band_tail_cols: Q4BufU8::Owned(band_tail_cols),
            tail_row_scales: Q4BufU16::Owned(tail_row_scales),
            tail_row_packed: Q4BufU8::Owned(tail_row_packed),
        };
        true
    }

    /// Append this matrix in 64-byte-aligned `Packed4x32` binary format to `out` (starting from an
    /// aligned offset in `out`). Used by the worker's local prepacked disk cache so cold expert
    /// reloads can zero-copy `mmap` directly into `Q4Storage::Packed4x32` without re-running `pack4x32()`.
    pub fn write_packed4x32_region(&self, row_frac: &[i32], out: &mut Vec<u8>) -> Result<()> {
        ensure!(row_frac.len() == self.rows, "packed4x32: row_frac len mismatch");
        let Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            band_tail_cols,
            tail_row_scales,
            tail_row_packed,
        } = &self.storage
        else {
            anyhow::bail!("write_packed4x32_region requires Packed4x32 storage");
        };
        let pad64 = |v: &mut Vec<u8>| {
            let rem = v.len() & 63;
            if rem != 0 {
                v.resize(v.len() + (64 - rem), 0);
            }
        };
        pad64(out);
        let hdr_start = out.len();
        // 64-byte region header:
        // [0..4] rows, [4..8] cols, [8..12] n_groups, [12..16] flags(1=packed4x32)
        // [16..24] band_scales_len (u16 count), [24..32] band_panels_len (bytes),
        // [32..40] band_tail_cols_len (bytes), [40..48] tail_row_scales_len (u16 count),
        // [48..56] tail_row_packed_len (bytes), [56..64] total_region_bytes (aligned to 64)
        out.resize(hdr_start + 64, 0);
        out[hdr_start..hdr_start + 4].copy_from_slice(&(self.rows as u32).to_le_bytes());
        out[hdr_start + 4..hdr_start + 8].copy_from_slice(&(self.cols as u32).to_le_bytes());
        out[hdr_start + 8..hdr_start + 12].copy_from_slice(&(self.n_groups as u32).to_le_bytes());
        out[hdr_start + 12..hdr_start + 16].copy_from_slice(&1u32.to_le_bytes());
        out[hdr_start + 16..hdr_start + 24].copy_from_slice(&(band_scales.len() as u64).to_le_bytes());
        out[hdr_start + 24..hdr_start + 32].copy_from_slice(&(band_panels.len() as u64).to_le_bytes());
        out[hdr_start + 32..hdr_start + 40].copy_from_slice(&(band_tail_cols.len() as u64).to_le_bytes());
        out[hdr_start + 40..hdr_start + 48].copy_from_slice(&(tail_row_scales.len() as u64).to_le_bytes());
        out[hdr_start + 48..hdr_start + 56].copy_from_slice(&(tail_row_packed.len() as u64).to_le_bytes());

        // 1. row_frac (4 * rows bytes), then pad to 64
        for &f in row_frac {
            out.extend_from_slice(&f.to_le_bytes());
        }
        pad64(out);
        // 2. band_scales (u16 LE), pad to 64
        for &s in band_scales.iter() {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pad64(out);
        // 3. band_panels (64-byte cache lines), pad to 64
        out.extend_from_slice(band_panels);
        pad64(out);
        // 4. band_tail_cols, pad to 64
        out.extend_from_slice(band_tail_cols);
        pad64(out);
        // 5. tail_row_scales, pad to 64
        for &s in tail_row_scales.iter() {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pad64(out);
        // 6. tail_row_packed, pad to 64
        out.extend_from_slice(tail_row_packed);
        pad64(out);

        let total_len = (out.len() - hdr_start) as u64;
        out[hdr_start + 56..hdr_start + 64].copy_from_slice(&total_len.to_le_bytes());
        Ok(())
    }

    /// Zero-copy map a single 64-byte-aligned `Packed4x32` region directly from `owner` at `offset`.
    /// Returns `(Q4Matrix, row_frac, next_offset)`.
    ///
    /// # Safety
    /// `owner.as_ref()` must return stable, immutable memory for as long as `owner` lives.
    pub unsafe fn from_packed4x32_mapped(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
        expect_rows: usize,
        expect_cols: usize,
    ) -> Result<(Self, Vec<i32>, usize)> {
        let bytes = (*owner).as_ref();
        ensure!(offset.is_multiple_of(64), "packed4x32: region offset not 64-byte aligned");
        ensure!(offset + 64 <= bytes.len(), "packed4x32: truncated region header");
        let h = &bytes[offset..offset + 64];
        let rows = u32::from_le_bytes(h[0..4].try_into().unwrap()) as usize;
        let cols = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        let n_groups = u32::from_le_bytes(h[8..12].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(h[12..16].try_into().unwrap());
        ensure!(flags == 1, "packed4x32: unsupported flags {flags}");
        ensure!(
            rows == expect_rows && cols == expect_cols && n_groups == cols.div_ceil(Q4_GROUP_SIZE),
            "packed4x32: dimension mismatch ({rows}x{cols} vs expected {expect_rows}x{expect_cols})"
        );
        let bs_len = u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize;
        let bp_len = u64::from_le_bytes(h[24..32].try_into().unwrap()) as usize;
        let bt_len = u64::from_le_bytes(h[32..40].try_into().unwrap()) as usize;
        let ts_len = u64::from_le_bytes(h[40..48].try_into().unwrap()) as usize;
        let tp_len = u64::from_le_bytes(h[48..56].try_into().unwrap()) as usize;
        let total_len = u64::from_le_bytes(h[56..64].try_into().unwrap()) as usize;

        let n_bands = rows / 4;
        let full_rows = n_bands * 4;
        let n_full_groups = cols / 32;
        let tail_cols = cols - n_full_groups * 32;
        let tail_rows = rows - full_rows;
        ensure!(bs_len == n_bands * n_groups * 4, "packed4x32: bad band_scales len");
        ensure!(bp_len == n_bands * n_full_groups * 64, "packed4x32: bad band_panels len");
        ensure!(bt_len == full_rows * q4_row_packed_bytes(tail_cols), "packed4x32: bad band_tail_cols len");
        ensure!(ts_len == tail_rows * n_groups, "packed4x32: bad tail_row_scales len");
        ensure!(tp_len == tail_rows * q4_row_packed_bytes(cols), "packed4x32: bad tail_row_packed len");

        let align64 = |x: usize| (x + 63) & !63;
        let mut pos = offset + 64;
        ensure!(pos + rows * 4 <= bytes.len(), "packed4x32: truncated row_frac");
        let mut rf = Vec::with_capacity(rows);
        for i in 0..rows {
            rf.push(i32::from_le_bytes(bytes[pos + 4 * i..pos + 4 * i + 4].try_into().unwrap()));
        }
        pos = align64(pos + rows * 4);

        let bs_off = pos;
        pos = align64(pos + bs_len * 2);
        let bp_off = pos;
        pos = align64(pos + bp_len);
        let bt_off = pos;
        pos = align64(pos + bt_len);
        let ts_off = pos;
        pos = align64(pos + ts_len * 2);
        let tp_off = pos;
        pos = align64(pos + tp_len);

        ensure!(pos == offset + total_len && pos <= bytes.len(), "packed4x32: region size mismatch");

        let band_scales = unsafe { Q4BufU16::mapped(owner.clone(), bs_off, bs_len)? };
        let band_panels = unsafe { Q4BufU8::mapped(owner.clone(), bp_off, bp_len)? };
        let band_tail_cols = unsafe { Q4BufU8::mapped(owner.clone(), bt_off, bt_len)? };
        let tail_row_scales = unsafe { Q4BufU16::mapped(owner.clone(), ts_off, ts_len)? };
        let tail_row_packed = unsafe { Q4BufU8::mapped(owner, tp_off, tp_len)? };

        Ok((
            Self {
                rows,
                cols,
                n_groups,
                storage: Q4Storage::Packed4x32 {
                    band_scales,
                    band_panels,
                    band_tail_cols,
                    tail_row_scales,
                    tail_row_packed,
                },
            },
            rf,
            pos,
        ))
    }

    #[inline]
    pub fn group_scale(&self, r: usize, g: usize) -> u16 {
        match &self.storage {
            Q4Storage::RowMajor { scales, .. } => scales[r * self.n_groups + g],
            Q4Storage::Packed4x32 {
                band_scales,
                tail_row_scales,
                ..
            } => {
                let full_rows = (self.rows / 4) * 4;
                if r < full_rows {
                    band_scales[((r / 4) * self.n_groups + g) * 4 + (r % 4)]
                } else {
                    tail_row_scales[(r - full_rows) * self.n_groups + g]
                }
            }
        }
    }

    #[inline]
    pub fn get_q(&self, r: usize, c: usize) -> i8 {
        match &self.storage {
            Q4Storage::RowMajor { packed, .. } => {
                let rb = q4_row_packed_bytes(self.cols);
                decode_nibble(packed[r * rb + c / 2], (c & 1) == 1)
            }
            Q4Storage::Packed4x32 {
                band_panels,
                band_tail_cols,
                tail_row_packed,
                ..
            } => {
                let full_rows = (self.rows / 4) * 4;
                let n_full_groups = self.cols / 32;
                let full_cols = n_full_groups * 32;
                if r < full_rows {
                    if c < full_cols {
                        let rb = r / 4;
                        let rr = r % 4;
                        let g = c / 32;
                        let ci = c % 32;
                        let byte = band_panels[(rb * n_full_groups + g) * 64 + rr * 16 + (ci & 15)];
                        decode_nibble(byte, ci >= 16)
                    } else {
                        let tc = c - full_cols;
                        let tcb = q4_row_packed_bytes(self.cols - full_cols);
                        decode_nibble(band_tail_cols[r * tcb + tc / 2], (tc & 1) == 1)
                    }
                } else {
                    let rb = q4_row_packed_bytes(self.cols);
                    decode_nibble(tail_row_packed[(r - full_rows) * rb + c / 2], (c & 1) == 1)
                }
            }
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> i64 {
        (self.group_scale(r, c / Q4_GROUP_SIZE) as i64) * (self.get_q(r, c) as i64)
    }

    pub fn max_row_norm(&self) -> f64 {
        use rayon::prelude::*;
        let best_sq: f64 = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let mut sum_sq = 0.0f64;
                for g in 0..self.n_groups {
                    let m = self.group_scale(r, g) as f64;
                    if m == 0.0 {
                        continue;
                    }
                    let c0 = g * Q4_GROUP_SIZE;
                    let c1 = (c0 + Q4_GROUP_SIZE).min(self.cols);
                    let mut g_sq = 0i64;
                    for c in c0..c1 {
                        let q = self.get_q(r, c) as i64;
                        g_sq += q * q;
                    }
                    sum_sq += (m * m) * (g_sq as f64);
                }
                sum_sq
            })
            .reduce(|| 0.0f64, f64::max);
        best_sq.sqrt() * (1.0 + 1e-12) + 1.0
    }

    pub fn corrupt_first_weight(&mut self) {
        match &mut self.storage {
            Q4Storage::RowMajor { scales, packed } => {
                if !scales.is_empty() && !packed.is_empty() {
                    if scales[0] == 0 {
                        scales[0] = 1;
                    }
                    let q0 = decode_nibble(packed[0], false);
                    let q1 = decode_nibble(packed[0], true);
                    let new_q0 = if q0 < Q4_MAX_Q { q0 + 1 } else { q0 - 1 };
                    packed[0] = encode_nibble_pair(new_q0, q1);
                }
            }
            Q4Storage::Packed4x32 {
                band_scales,
                band_panels,
                ..
            } => {
                let bs = band_scales.make_mut();
                let bp = band_panels.make_mut();
                if !bs.is_empty() && !bp.is_empty() {
                    if bs[0] == 0 {
                        bs[0] = 1;
                    }
                    let q0 = decode_nibble(bp[0], false);
                    let q1 = decode_nibble(bp[0], true);
                    let new_q0 = if q0 < Q4_MAX_Q { q0 + 1 } else { q0 - 1 };
                    bp[0] = encode_nibble_pair(new_q0, q1);
                }
            }
        }
    }

    pub fn corrupt_first_row_scales(&mut self) {
        match &mut self.storage {
            Q4Storage::RowMajor { scales, .. } => {
                for g in 0..self.n_groups {
                    scales[g] /= 2;
                }
            }
            Q4Storage::Packed4x32 { band_scales, .. } => {
                let bs = band_scales.make_mut();
                for g in 0..self.n_groups {
                    bs[g * 4] /= 2;
                }
            }
        }
    }

    pub fn rt_mul_batch(&self, rs: &[&[u64]]) -> Vec<Vec<u64>> {
        self.rt_mul_batch_row_subset(rs, &[[0, self.rows]])
    }

    /// Exact batched `v_s = sum_{r in row_ranges} r_s[r] * W[r, :] mod P` over `F_P`, using
    /// overflow-free `lo30/hi31` `i64` accumulation (zero `i128` in the inner loop).
    /// `rs[s]` must have length `self.rows` (indexed by original row `r`).
    pub fn rt_mul_batch_row_subset(&self, rs: &[&[u64]], row_ranges: &[[usize; 2]]) -> Vec<Vec<u64>> {
        use rayon::prelude::*;
        let nsets = rs.len();
        if nsets == 0 {
            return Vec::new();
        }
        for r in rs {
            assert_eq!(r.len(), self.rows);
        }
        let cols = self.cols;
        let n_groups = self.n_groups;
        if row_ranges.is_empty() || cols == 0 {
            return vec![vec![0u64; cols]; nsets];
        }

        let group_chunks: Vec<usize> = (0..n_groups).step_by(4).collect();
        let chunk_results: Vec<(usize, usize, Vec<u64>)> = group_chunks
            .into_par_iter()
            .map(|g_start| {
                let g_end = (g_start + 4).min(n_groups);
                let c_start = g_start * Q4_GROUP_SIZE;
                let c_end = (g_end * Q4_GROUP_SIZE).min(cols);
                let clen = c_end - c_start;
                let mut acc_lo = vec![0i64; nsets * clen];
                let mut acc_hi = vec![0i64; nsets * clen];
                let mut qbuf = [0i64; Q4_GROUP_SIZE];
                match &self.storage {
                    Q4Storage::RowMajor { scales, packed } => {
                        let rb = q4_row_packed_bytes(cols);
                        for g in g_start..g_end {
                            let c0 = g * Q4_GROUP_SIZE;
                            let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                            let glen = c1 - c0;
                            let off_in_chunk = c0 - c_start;
                            let byte_c0 = c0 / 2;
                            for &[ra, rb_end] in row_ranges {
                                let rb_end = rb_end.min(self.rows);
                                for r in ra..rb_end {
                                    let m = scales[r * n_groups + g] as i128;
                                    if m == 0 {
                                        continue;
                                    }
                                    let row_p = &packed[r * rb + byte_c0..];
                                    let mut k = 0usize;
                                    while k + 1 < glen {
                                        let b = row_p[k / 2];
                                        qbuf[k] = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i64;
                                        qbuf[k + 1] = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as i64;
                                        k += 2;
                                    }
                                    if k < glen {
                                        qbuf[k] = ((row_p[k / 2] & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i64;
                                    }
                                    for s in 0..nsets {
                                        let rm_s = to_signed(reduce_i128((rs[s][r] as i128) * m));
                                        let lo = (rm_s & 0x3FFF_FFFF) as i64;
                                        let hi = (rm_s >> 30) as i64;
                                        let dst_lo = &mut acc_lo[s * clen + off_in_chunk..s * clen + off_in_chunk + glen];
                                        let dst_hi = &mut acc_hi[s * clen + off_in_chunk..s * clen + off_in_chunk + glen];
                                        for j in 0..glen {
                                            let qv = qbuf[j];
                                            dst_lo[j] += lo * qv;
                                            dst_hi[j] += hi * qv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Q4Storage::Packed4x32 { .. } => {
                        for g in g_start..g_end {
                            let c0 = g * Q4_GROUP_SIZE;
                            let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                            let glen = c1 - c0;
                            let off_in_chunk = c0 - c_start;
                            for &[ra, rb_end] in row_ranges {
                                let rb_end = rb_end.min(self.rows);
                                for r in ra..rb_end {
                                    let m = self.group_scale(r, g) as i128;
                                    if m == 0 {
                                        continue;
                                    }
                                    for j in 0..glen {
                                        qbuf[j] = self.get_q(r, c0 + j) as i64;
                                    }
                                    for s in 0..nsets {
                                        let rm_s = to_signed(reduce_i128((rs[s][r] as i128) * m));
                                        let lo = (rm_s & 0x3FFF_FFFF) as i64;
                                        let hi = (rm_s >> 30) as i64;
                                        let dst_lo = &mut acc_lo[s * clen + off_in_chunk..s * clen + off_in_chunk + glen];
                                        let dst_hi = &mut acc_hi[s * clen + off_in_chunk..s * clen + off_in_chunk + glen];
                                        for j in 0..glen {
                                            let qv = qbuf[j];
                                            dst_lo[j] += lo * qv;
                                            dst_hi[j] += hi * qv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let reduced: Vec<u64> = acc_lo
                    .into_iter()
                    .zip(acc_hi)
                    .map(|(lo, hi)| reduce_i128((lo as i128) + ((hi as i128) << 30)))
                    .collect();
                (c_start, clen, reduced)
            })
            .collect();

        let mut out = vec![vec![0u64; cols]; nsets];
        for (c_start, clen, reduced) in chunk_results {
            for s in 0..nsets {
                out[s][c_start..c_start + clen].copy_from_slice(&reduced[s * clen..(s + 1) * clen]);
            }
        }
        out
    }

    /// Compute per-group Freivalds projections `v_{s, g} = sum_{r in group_ranges[g]} r_s[r] * W[r, :] mod P`
    /// across all `group_ranges` (e.g., all `E` MoE experts' gate+up rows + optional shared block)
    /// in ONE parallel pass over the matrix, returning `[group][set][cols]`.
    pub fn rt_mul_batch_row_groups(&self, rs: &[&[u64]], group_ranges: &[Vec<[usize; 2]>]) -> Vec<Vec<Vec<u64>>> {
        use rayon::prelude::*;
        let nsets = rs.len();
        if nsets == 0 || group_ranges.is_empty() {
            return vec![vec![vec![0u64; self.cols]; nsets]; group_ranges.len()];
        }
        for r in rs {
            assert_eq!(r.len(), self.rows);
        }
        let cols = self.cols;
        let n_groups = self.n_groups;
        let rb_packed = q4_row_packed_bytes(cols);
        group_ranges
            .par_iter()
            .map(|ranges| {
                let mut acc_lo = vec![0i64; nsets * cols];
                let mut acc_hi = vec![0i64; nsets * cols];
                let mut qbuf = [0i64; Q4_GROUP_SIZE];
                match &self.storage {
                    Q4Storage::RowMajor { scales, packed } => {
                        for &[ra, rb_end] in ranges {
                            let rb_end = rb_end.min(self.rows);
                            for r in ra..rb_end {
                                let row_sc = &scales[r * n_groups..(r + 1) * n_groups];
                                let row_pk = &packed[r * rb_packed..(r + 1) * rb_packed];
                                for g in 0..n_groups {
                                    let m = row_sc[g] as i128;
                                    if m == 0 {
                                        continue;
                                    }
                                    let c0 = g * Q4_GROUP_SIZE;
                                    let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                                    let glen = c1 - c0;
                                    let pk = &row_pk[c0 / 2..];
                                    let mut k = 0usize;
                                    while k + 1 < glen {
                                        let b = pk[k / 2];
                                        qbuf[k] = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i64;
                                        qbuf[k + 1] = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as i64;
                                        k += 2;
                                    }
                                    if k < glen {
                                        qbuf[k] = ((pk[k / 2] & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i64;
                                    }
                                    for s in 0..nsets {
                                        let rm_s = to_signed(reduce_i128((rs[s][r] as i128) * m));
                                        let lo = (rm_s & 0x3FFF_FFFF) as i64;
                                        let hi = (rm_s >> 30) as i64;
                                        let dst_lo = &mut acc_lo[s * cols + c0..s * cols + c1];
                                        let dst_hi = &mut acc_hi[s * cols + c0..s * cols + c1];
                                        for j in 0..glen {
                                            let qv = qbuf[j];
                                            dst_lo[j] += lo * qv;
                                            dst_hi[j] += hi * qv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Q4Storage::Packed4x32 { .. } => {
                        for &[ra, rb_end] in ranges {
                            let rb_end = rb_end.min(self.rows);
                            for r in ra..rb_end {
                                for g in 0..n_groups {
                                    let m = self.group_scale(r, g) as i128;
                                    if m == 0 {
                                        continue;
                                    }
                                    let c0 = g * Q4_GROUP_SIZE;
                                    let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                                    let glen = c1 - c0;
                                    for j in 0..glen {
                                        qbuf[j] = self.get_q(r, c0 + j) as i64;
                                    }
                                    for s in 0..nsets {
                                        let rm_s = to_signed(reduce_i128((rs[s][r] as i128) * m));
                                        let lo = (rm_s & 0x3FFF_FFFF) as i64;
                                        let hi = (rm_s >> 30) as i64;
                                        let dst_lo = &mut acc_lo[s * cols + c0..s * cols + c1];
                                        let dst_hi = &mut acc_hi[s * cols + c0..s * cols + c1];
                                        for j in 0..glen {
                                            let qv = qbuf[j];
                                            dst_lo[j] += lo * qv;
                                            dst_hi[j] += hi * qv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (0..nsets)
                    .map(|s| {
                        let base = s * cols;
                        (0..cols)
                            .map(|c| reduce_i128((acc_lo[base + c] as i128) + ((acc_hi[base + c] as i128) << 30)))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    pub fn apply(&self, s: &[u64], n: usize) -> Result<Vec<u64>> {
        ensure!(s.len() == n * self.cols, "q4_g32: share size mismatch");
        if self.rows == 0 || n == 0 {
            return Ok(vec![0u64; n * self.rows]);
        }
        let limbs = split_limbs_5x12(s);
        use rayon::prelude::*;
        if n == 1 {
            let a = [
                limbs[0].as_slice(),
                limbs[1].as_slice(),
                limbs[2].as_slice(),
                limbs[3].as_slice(),
                limbs[4].as_slice(),
            ];
            let mut out = vec![0u64; self.rows];
            out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
                apply_q4_row_block_n1(self, bi * 64, chunk, a);
            });
            return Ok(out);
        }
        let a_toks: Vec<[&[i16]; 5]> = (0..n)
            .map(|t| {
                let off = t * self.cols;
                [
                    &limbs[0][off..off + self.cols],
                    &limbs[1][off..off + self.cols],
                    &limbs[2][off..off + self.cols],
                    &limbs[3][off..off + self.cols],
                    &limbs[4][off..off + self.cols],
                ]
            })
            .collect();
        let mut row_major = vec![0u64; self.rows * n];
        row_major
            .par_chunks_mut(64 * n)
            .enumerate()
            .for_each(|(bi, chunk)| {
                let nr = chunk.len() / n;
                apply_q4_row_block_multi(self, bi * 64, nr, chunk, &a_toks);
            });
        let mut out = vec![0u64; n * self.rows];
        for r in 0..self.rows {
            let row = &row_major[r * n..(r + 1) * n];
            for t in 0..n {
                out[t * self.rows + r] = row[t];
            }
        }
        Ok(out)
    }

    /// Plaintext FP32 matrix-vector product `y[r] = 2^(-row_frac[r]) * sum_c W_eff[r, c] * x[c]`
    /// using the exact `q4_g32` weights (`W_eff = m_{r,g} * q_{r,g,k}`).
    pub fn matvec_f32(&self, row_frac: &[i32], x: &[f32]) -> Result<Vec<f32>> {
        let mut out = self.matvec_f32_batch(row_frac, &[x])?;
        Ok(out.remove(0))
    }

    /// Batched plaintext FP32 matrix-vector product for `xs.len()` input vectors in a single
    /// bandwidth-amortized pass over the `q4_g32` weights (AVX-512F / AVX2+FMA / scalar + rayon).
    /// Used by client-side verified `Q4LocalHead` (`lm_head`) and native MTP Layer 46 drafting.
    pub fn matvec_f32_batch(&self, row_frac: &[i32], xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        use rayon::prelude::*;
        ensure!(row_frac.len() == self.rows, "row_frac length mismatch");
        let n = xs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        for (i, x) in xs.iter().enumerate() {
            ensure!(
                x.len() == self.cols,
                "matvec_f32_batch input {i} length {} != cols {}",
                x.len(),
                self.cols
            );
        }
        let rows = self.rows;
        let cols = self.cols;
        let n_groups = self.n_groups;
        let mut row_major = vec![0.0f32; rows * n];

        let run_chunk = |r0: usize, chunk: &mut [f32]| {
            let nr = chunk.len() / n;
            match &self.storage {
                Q4Storage::Packed4x32 {
                    band_scales,
                    band_panels,
                    band_tail_cols,
                    tail_row_scales,
                    tail_row_packed,
                } => {
                    let full_rows = (rows / 4) * 4;
                    let n_full_groups = cols / 32;
                    let full_cols = n_full_groups * 32;
                    let tail_cols = cols - full_cols;
                    let tcb = q4_row_packed_bytes(tail_cols);
                    let mut ri = 0usize;
                    while ri < nr {
                        let r = r0 + ri;
                        if r < full_rows && (r & 3) == 0 && ri + 4 <= nr {
                            let rb = r / 4;
                            let bs = &band_scales[rb * n_groups * 4..(rb + 1) * n_groups * 4];
                            let bp = &band_panels
                                [rb * n_full_groups * 64..(rb + 1) * n_full_groups * 64];
                            let out4 = &mut chunk[ri * n..(ri + 4) * n];
                            q4_packed_band_f32(bs, bp, n_full_groups, xs, out4);
                            if tail_cols > 0 {
                                for rr in 0..4 {
                                    let row_r = r + rr;
                                    let sc = bs[(n_groups - 1) * 4 + rr] as f32;
                                    let tp = &band_tail_cols[row_r * tcb..(row_r + 1) * tcb];
                                    for (t, x) in xs.iter().enumerate() {
                                        let mut acc = 0.0f32;
                                        for tc in 0..tail_cols {
                                            let q = decode_nibble(tp[tc / 2], (tc & 1) == 1) as f32;
                                            acc += q * x[full_cols + tc];
                                        }
                                        out4[rr * n + t] += sc * acc;
                                    }
                                }
                            }
                            for rr in 0..4 {
                                let mul = pow2_f32(-row_frac[r + rr]);
                                for t in 0..n {
                                    out4[rr * n + t] *= mul;
                                }
                            }
                            ri += 4;
                        } else {
                            // Single row (tail row or unaligned chunk start)
                            let mul = pow2_f32(-row_frac[r]);
                            let out_row = &mut chunk[ri * n..(ri + 1) * n];
                            if r >= full_rows {
                                let tr = r - full_rows;
                                let rb_bytes = q4_row_packed_bytes(cols);
                                let scs = &tail_row_scales[tr * n_groups..(tr + 1) * n_groups];
                                let pk = &tail_row_packed[tr * rb_bytes..(tr + 1) * rb_bytes];
                                q4_row_major_single_f32(scs, pk, cols, xs, mul, out_row);
                            } else {
                                let rb = r / 4;
                                let rr = r % 4;
                                let bs = &band_scales[rb * n_groups * 4..(rb + 1) * n_groups * 4];
                                let bp = &band_panels
                                    [rb * n_full_groups * 64..(rb + 1) * n_full_groups * 64];
                                for (t, x) in xs.iter().enumerate() {
                                    let mut total = 0.0f32;
                                    for g in 0..n_full_groups {
                                        let sc = bs[g * 4 + rr] as f32;
                                        let row_b = &bp[g * 64 + rr * 16..g * 64 + rr * 16 + 16];
                                        let xg = &x[g * 32..g * 32 + 32];
                                        let mut acc = 0.0f32;
                                        for k in 0..16 {
                                            let b = row_b[k];
                                            let q0 = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as f32;
                                            let q1 = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as f32;
                                            acc += q0 * xg[k] + q1 * xg[k + 16];
                                        }
                                        total += sc * acc;
                                    }
                                    if tail_cols > 0 {
                                        let sc = bs[(n_groups - 1) * 4 + rr] as f32;
                                        let tp = &band_tail_cols[r * tcb..(r + 1) * tcb];
                                        let mut acc = 0.0f32;
                                        for tc in 0..tail_cols {
                                            let q = decode_nibble(tp[tc / 2], (tc & 1) == 1) as f32;
                                            acc += q * x[full_cols + tc];
                                        }
                                        total += sc * acc;
                                    }
                                    out_row[t] = total * mul;
                                }
                            }
                            ri += 1;
                        }
                    }
                }
                Q4Storage::RowMajor { scales, packed } => {
                    let rb_bytes = q4_row_packed_bytes(cols);
                    for ri in 0..nr {
                        let r = r0 + ri;
                        let mul = pow2_f32(-row_frac[r]);
                        let scs = &scales[r * n_groups..(r + 1) * n_groups];
                        let pk = &packed[r * rb_bytes..(r + 1) * rb_bytes];
                        q4_row_major_single_f32(
                            scs,
                            pk,
                            cols,
                            xs,
                            mul,
                            &mut chunk[ri * n..(ri + 1) * n],
                        );
                    }
                }
            }
        };

        if rows >= 256 {
            row_major
                .par_chunks_mut(64 * n)
                .enumerate()
                .for_each(|(bi, chunk)| run_chunk(bi * 64, chunk));
        } else {
            run_chunk(0, &mut row_major);
        }

        let mut out = vec![vec![0.0f32; rows]; n];
        for r in 0..rows {
            let row = &row_major[r * n..(r + 1) * n];
            for t in 0..n {
                out[t][r] = row[t];
            }
        }
        Ok(out)
    }
}

#[inline(always)]
fn pow2_f32(e: i32) -> f32 {
    if (-126..=127).contains(&e) {
        f32::from_bits(((e + 127) as u32) << 23)
    } else {
        2.0f32.powi(e)
    }
}

fn q4_row_major_single_f32(
    scs: &[u16],
    pk: &[u8],
    cols: usize,
    xs: &[&[f32]],
    mul: f32,
    out: &mut [f32],
) {
    let n_groups = cols.div_ceil(Q4_GROUP_SIZE);
    for (t, x) in xs.iter().enumerate() {
        let mut total = 0.0f32;
        for g in 0..n_groups {
            let sc = scs[g] as f32;
            let c0 = g * Q4_GROUP_SIZE;
            let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
            let mut acc = 0.0f32;
            let mut c = c0;
            while c + 1 < c1 {
                let b = pk[c / 2];
                let q0 = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as f32;
                let q1 = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as f32;
                acc += q0 * x[c] + q1 * x[c + 1];
                c += 2;
            }
            if c < c1 {
                let q0 = decode_nibble(pk[c / 2], (c & 1) == 1) as f32;
                acc += q0 * x[c];
            }
            total += sc * acc;
        }
        out[t] = total * mul;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512f_f32() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q4_packed_band_f32_avx512(
    bs: &[u16],
    bp: &[u8],
    n_full_groups: usize,
    xs: &[&[f32]],
    out4: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = xs.len();
    out4.fill(0.0);
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(Q4_NIBBLE_BIAS);
    // Process tokens in tiles of up to 4 so weight unpacks (8 ZMMs) + accumulators (<=16 ZMMs)
    // stay 100% in ZMM registers with zero stack spills.
    let mut t0 = 0usize;
    while t0 < n {
        let tn = (n - t0).min(4);
        let mut acc = [[_mm512_setzero_ps(); 4]; 4]; // acc[ti][rr]
        let mut g = 0usize;
        while g < n_full_groups {
            unsafe {
                let panel = bp.as_ptr().add(g * 64);
                let scs = bs.as_ptr().add(g * 4);
                let mut qlo_s = [_mm512_setzero_ps(); 4];
                let mut qhi_s = [_mm512_setzero_ps(); 4];
                for rr in 0..4 {
                    let raw = _mm_loadu_si128(panel.add(rr * 16) as *const __m128i);
                    let lo = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                    let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                    let sc = _mm512_set1_ps(*scs.add(rr) as f32);
                    qlo_s[rr] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), sc);
                    qhi_s[rr] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), sc);
                }
                let c_off = g * 32;
                for ti in 0..tn {
                    let xp = xs[t0 + ti].as_ptr().add(c_off);
                    let xlo = _mm512_loadu_ps(xp);
                    let xhi = _mm512_loadu_ps(xp.add(16));
                    acc[ti][0] = _mm512_fmadd_ps(qlo_s[0], xlo, _mm512_fmadd_ps(qhi_s[0], xhi, acc[ti][0]));
                    acc[ti][1] = _mm512_fmadd_ps(qlo_s[1], xlo, _mm512_fmadd_ps(qhi_s[1], xhi, acc[ti][1]));
                    acc[ti][2] = _mm512_fmadd_ps(qlo_s[2], xlo, _mm512_fmadd_ps(qhi_s[2], xhi, acc[ti][2]));
                    acc[ti][3] = _mm512_fmadd_ps(qlo_s[3], xlo, _mm512_fmadd_ps(qhi_s[3], xhi, acc[ti][3]));
                }
            }
            g += 1;
        }
        for ti in 0..tn {
            for rr in 0..4 {
                out4[rr * n + (t0 + ti)] = _mm512_reduce_add_ps(acc[ti][rr]);
            }
        }
        t0 += tn;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_packed_band_f32_avx2(
    bs: &[u16],
    bp: &[u8],
    n_full_groups: usize,
    xs: &[&[f32]],
    out4: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = xs.len();
    out4.fill(0.0);
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(Q4_NIBBLE_BIAS);
    let mut t0 = 0usize;
    while t0 < n {
        let tn = (n - t0).min(2);
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        for g in 0..n_full_groups {
            unsafe {
                let panel = bp.as_ptr().add(g * 64);
                let scs = bs.as_ptr().add(g * 4);
                let c_off = g * 32;
                for rr in 0..4 {
                    let raw = _mm_loadu_si128(panel.add(rr * 16) as *const __m128i);
                    let lo = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                    let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                    let sc = _mm256_set1_ps(*scs.add(rr) as f32);
                    let q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), sc);
                    let q1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), sc);
                    let q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), sc);
                    let q3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), sc);
                    for ti in 0..tn {
                        let xp = xs[t0 + ti].as_ptr().add(c_off);
                        let mut a = acc[ti][rr];
                        a = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xp), a);
                        a = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(8)), a);
                        a = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp.add(16)), a);
                        a = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(24)), a);
                        acc[ti][rr] = a;
                    }
                }
            }
        }
        for ti in 0..tn {
            for rr in 0..4 {
                let hi128 = _mm256_extractf128_ps(acc[ti][rr], 1);
                let lo128 = _mm256_castps256_ps128(acc[ti][rr]);
                let s4 = _mm_add_ps(lo128, hi128);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                out4[rr * n + (t0 + ti)] = _mm_cvtss_f32(s1);
            }
        }
        t0 += tn;
    }
}

fn q4_packed_band_f32(
    bs: &[u16],
    bp: &[u8],
    n_full_groups: usize,
    xs: &[&[f32]],
    out4: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f_f32() {
            unsafe {
                q4_packed_band_f32_avx512(bs, bp, n_full_groups, xs, out4);
            }
            return;
        }
        if has_avx2() {
            unsafe {
                q4_packed_band_f32_avx2(bs, bp, n_full_groups, xs, out4);
            }
            return;
        }
    }
    let n = xs.len();
    out4.fill(0.0);
    for g in 0..n_full_groups {
        let c_off = g * 32;
        for rr in 0..4 {
            let sc = bs[g * 4 + rr] as f32;
            let row_b = &bp[g * 64 + rr * 16..g * 64 + rr * 16 + 16];
            for (t, x) in xs.iter().enumerate() {
                let xg = &x[c_off..c_off + 32];
                let mut acc = 0.0f32;
                for k in 0..16 {
                    let b = row_b[k];
                    let q0 = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as f32;
                    let q1 = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as f32;
                    acc += q0 * xg[k] + q1 * xg[k + 16];
                }
                out4[rr * n + t] += sc * acc;
            }
        }
    }
}

// ================================================================================================
// Runtime CPU Feature Detection & Pure-Integer 5-Limb Base-2^12 SIMD Kernels
// ================================================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_vnni() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_bw() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum_epi32_512_to_i64(v: std::arch::x86_64::__m512i) -> i64 {
    use std::arch::x86_64::*;
    // Pure in-register 16x i32 -> 8x i64 -> scalar i64 (zero stack store!)
    let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
    let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1));
    let s8 = _mm512_add_epi64(lo, hi);
    let s4 = _mm256_add_epi64(_mm512_castsi512_si256(s8), _mm512_extracti64x4_epi64(s8, 1));
    let s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
    let hi64 = _mm_unpackhi_epi64(s2, s2);
    _mm_cvtsi128_si64(_mm_add_epi64(s2, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_256_to_i64(v: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::*;
    let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
    let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1));
    let s4 = _mm256_add_epi64(lo, hi);
    let s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
    let hi64 = _mm_unpackhi_epi64(s2, s2);
    _mm_cvtsi128_si64(_mm_add_epi64(s2, hi64))
}

/// Zero-spill AVX-512 VNNI pure-integer 5-limb kernel (`4 rows × 1 token`, `vpdpwssd`).
/// Processes 8 consecutive 32-weight groups (256 cols = 512 B panels, 100% L1d hot) as two
/// explicit 2-row × 5-limb register blocks (`10` explicit ZMM accumulators + `5` ZMM inputs +
/// `3` temporaries = `18 <= 32` ZMM registers: **ZERO stack spills!**).
/// Measured 12% faster than a 28-ZMM single-pass variant on Sapphire Rapids (`c3-standard-8`)
/// because 18 live ZMMs completely avoid LLVM register spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw,avx512f")]
unsafe fn eval_band_4r_1t_avx512_vnni(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a: [&[i16]; 5],
) -> [[i64; 5]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[0i64; 5]; 4];
    let p0 = a[0].as_ptr();
    let p1 = a[1].as_ptr();
    let p2 = a[2].as_ptr();
    let p3 = a[3].as_ptr();
    let p4 = a[4].as_ptr();

    let mut g = 0usize;
    while g < n_full_groups {
        let g_end = (g + 8).min(n_full_groups);

        // Pass 1: rows 0 & 1 (10 explicit ZMM accumulators — zero stack spills!)
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let mut a4 = _mm512_setzero_si512();
        let mut b0 = _mm512_setzero_si512();
        let mut b1 = _mm512_setzero_si512();
        let mut b2 = _mm512_setzero_si512();
        let mut b3 = _mm512_setzero_si512();
        let mut b4 = _mm512_setzero_si512();

        let mut wp = unsafe { panels.add(g * 64) };
        let mut sp = unsafe { scales.add(g * 4) };
        if g_end < n_full_groups {
            unsafe {
                _mm_prefetch(panels.add(g_end * 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(panels.add(g_end * 64 + 64) as *const i8, _MM_HINT_T0);
            }
        }
        for gg in g..g_end {
            let off = gg * 32;
            unsafe {
                let x0 = _mm512_loadu_si512(p0.add(off) as *const _);
                let x1 = _mm512_loadu_si512(p1.add(off) as *const _);
                let x2 = _mm512_loadu_si512(p2.add(off) as *const _);
                let x3 = _mm512_loadu_si512(p3.add(off) as *const _);
                let x4 = _mm512_loadu_si512(p4.add(off) as *const _);

                let mv0 = _mm512_set1_epi16(*sp as i16);
                let raw0 = _mm_loadu_si128(wp as *const __m128i);
                let b32_0 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw0, mask0f)),
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f),
                    1,
                );
                let w0 = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32_0), bias8), mv0);
                a0 = _mm512_dpwssd_epi32(a0, w0, x0);
                a1 = _mm512_dpwssd_epi32(a1, w0, x1);
                a2 = _mm512_dpwssd_epi32(a2, w0, x2);
                a3 = _mm512_dpwssd_epi32(a3, w0, x3);
                a4 = _mm512_dpwssd_epi32(a4, w0, x4);

                let mv1 = _mm512_set1_epi16(*sp.add(1) as i16);
                let raw1 = _mm_loadu_si128(wp.add(16) as *const __m128i);
                let b32_1 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw1, mask0f)),
                    _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f),
                    1,
                );
                let w1 = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32_1), bias8), mv1);
                b0 = _mm512_dpwssd_epi32(b0, w1, x0);
                b1 = _mm512_dpwssd_epi32(b1, w1, x1);
                b2 = _mm512_dpwssd_epi32(b2, w1, x2);
                b3 = _mm512_dpwssd_epi32(b3, w1, x3);
                b4 = _mm512_dpwssd_epi32(b4, w1, x4);

                wp = wp.add(64);
                sp = sp.add(4);
            }
        }
        unsafe {
            out[0][0] += hsum_epi32_512_to_i64(a0);
            out[0][1] += hsum_epi32_512_to_i64(a1);
            out[0][2] += hsum_epi32_512_to_i64(a2);
            out[0][3] += hsum_epi32_512_to_i64(a3);
            out[0][4] += hsum_epi32_512_to_i64(a4);
            out[1][0] += hsum_epi32_512_to_i64(b0);
            out[1][1] += hsum_epi32_512_to_i64(b1);
            out[1][2] += hsum_epi32_512_to_i64(b2);
            out[1][3] += hsum_epi32_512_to_i64(b3);
            out[1][4] += hsum_epi32_512_to_i64(b4);
        }

        // Pass 2: rows 2 & 3 on the EXACT SAME 8 groups (512 B panels + 2.5 KiB x hot in L1d!)
        let mut c0 = _mm512_setzero_si512();
        let mut c1 = _mm512_setzero_si512();
        let mut c2 = _mm512_setzero_si512();
        let mut c3 = _mm512_setzero_si512();
        let mut c4 = _mm512_setzero_si512();
        let mut d0 = _mm512_setzero_si512();
        let mut d1 = _mm512_setzero_si512();
        let mut d2 = _mm512_setzero_si512();
        let mut d3 = _mm512_setzero_si512();
        let mut d4 = _mm512_setzero_si512();

        let mut wp = unsafe { panels.add(g * 64) };
        let mut sp = unsafe { scales.add(g * 4) };
        for gg in g..g_end {
            let off = gg * 32;
            unsafe {
                let x0 = _mm512_loadu_si512(p0.add(off) as *const _);
                let x1 = _mm512_loadu_si512(p1.add(off) as *const _);
                let x2 = _mm512_loadu_si512(p2.add(off) as *const _);
                let x3 = _mm512_loadu_si512(p3.add(off) as *const _);
                let x4 = _mm512_loadu_si512(p4.add(off) as *const _);

                let mv2 = _mm512_set1_epi16(*sp.add(2) as i16);
                let raw2 = _mm_loadu_si128(wp.add(32) as *const __m128i);
                let b32_2 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw2, mask0f)),
                    _mm_and_si128(_mm_srli_epi16(raw2, 4), mask0f),
                    1,
                );
                let w2 = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32_2), bias8), mv2);
                c0 = _mm512_dpwssd_epi32(c0, w2, x0);
                c1 = _mm512_dpwssd_epi32(c1, w2, x1);
                c2 = _mm512_dpwssd_epi32(c2, w2, x2);
                c3 = _mm512_dpwssd_epi32(c3, w2, x3);
                c4 = _mm512_dpwssd_epi32(c4, w2, x4);

                let mv3 = _mm512_set1_epi16(*sp.add(3) as i16);
                let raw3 = _mm_loadu_si128(wp.add(48) as *const __m128i);
                let b32_3 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw3, mask0f)),
                    _mm_and_si128(_mm_srli_epi16(raw3, 4), mask0f),
                    1,
                );
                let w3 = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32_3), bias8), mv3);
                d0 = _mm512_dpwssd_epi32(d0, w3, x0);
                d1 = _mm512_dpwssd_epi32(d1, w3, x1);
                d2 = _mm512_dpwssd_epi32(d2, w3, x2);
                d3 = _mm512_dpwssd_epi32(d3, w3, x3);
                d4 = _mm512_dpwssd_epi32(d4, w3, x4);

                wp = wp.add(64);
                sp = sp.add(4);
            }
        }
        unsafe {
            out[2][0] += hsum_epi32_512_to_i64(c0);
            out[2][1] += hsum_epi32_512_to_i64(c1);
            out[2][2] += hsum_epi32_512_to_i64(c2);
            out[2][3] += hsum_epi32_512_to_i64(c3);
            out[2][4] += hsum_epi32_512_to_i64(c4);
            out[3][0] += hsum_epi32_512_to_i64(d0);
            out[3][1] += hsum_epi32_512_to_i64(d1);
            out[3][2] += hsum_epi32_512_to_i64(d2);
            out[3][3] += hsum_epi32_512_to_i64(d3);
            out[3][4] += hsum_epi32_512_to_i64(d4);
        }

        g = g_end;
    }
    out
}

/// Zero-spill AVX-512 VNNI 4-token weight-reuse kernel (`1 row × 4 tokens × 5 limbs = 20`
/// explicit ZMM accumulators — fits cleanly inside AVX-512's 32 ZMM registers with ZERO stack
/// spills, unpacking & scaling `w_eff` ONCE across ALL FOUR tokens!).
/// Ideal for speculative decoding (`k=4..8`, `n=5..9`) and prompt prefill across dense and sparse MoE ops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw,avx512f")]
unsafe fn eval_band_4r_4t_avx512_vnni(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a0: [&[i16]; 5],
    a1: [&[i16]; 5],
    a2: [&[i16]; 5],
    a3: [&[i16]; 5],
) -> [[[i64; 5]; 4]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[[0i64; 5]; 4]; 4];
    let p0 = [a0[0].as_ptr(), a0[1].as_ptr(), a0[2].as_ptr(), a0[3].as_ptr(), a0[4].as_ptr()];
    let p1 = [a1[0].as_ptr(), a1[1].as_ptr(), a1[2].as_ptr(), a1[3].as_ptr(), a1[4].as_ptr()];
    let p2 = [a2[0].as_ptr(), a2[1].as_ptr(), a2[2].as_ptr(), a2[3].as_ptr(), a2[4].as_ptr()];
    let p3 = [a3[0].as_ptr(), a3[1].as_ptr(), a3[2].as_ptr(), a3[3].as_ptr(), a3[4].as_ptr()];

    let mut g = 0usize;
    while g < n_full_groups {
        let g_end = (g + 8).min(n_full_groups);
        for r in 0..4 {
            let mut t0_0 = _mm512_setzero_si512();
            let mut t0_1 = _mm512_setzero_si512();
            let mut t0_2 = _mm512_setzero_si512();
            let mut t0_3 = _mm512_setzero_si512();
            let mut t0_4 = _mm512_setzero_si512();

            let mut t1_0 = _mm512_setzero_si512();
            let mut t1_1 = _mm512_setzero_si512();
            let mut t1_2 = _mm512_setzero_si512();
            let mut t1_3 = _mm512_setzero_si512();
            let mut t1_4 = _mm512_setzero_si512();

            let mut t2_0 = _mm512_setzero_si512();
            let mut t2_1 = _mm512_setzero_si512();
            let mut t2_2 = _mm512_setzero_si512();
            let mut t2_3 = _mm512_setzero_si512();
            let mut t2_4 = _mm512_setzero_si512();

            let mut t3_0 = _mm512_setzero_si512();
            let mut t3_1 = _mm512_setzero_si512();
            let mut t3_2 = _mm512_setzero_si512();
            let mut t3_3 = _mm512_setzero_si512();
            let mut t3_4 = _mm512_setzero_si512();

            let mut wp = unsafe { panels.add(g * 64 + r * 16) };
            let mut sp = unsafe { scales.add(g * 4 + r) };
            for gg in g..g_end {
                let off = gg * 32;
                unsafe {
                    let mv = _mm512_set1_epi16(*sp as i16);
                    let raw = _mm_loadu_si128(wp as *const __m128i);
                    let b32 = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                        _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f),
                        1,
                    );
                    let w_eff = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32), bias8), mv);

                    t0_0 = _mm512_dpwssd_epi32(t0_0, w_eff, _mm512_loadu_si512(p0[0].add(off) as *const _));
                    t0_1 = _mm512_dpwssd_epi32(t0_1, w_eff, _mm512_loadu_si512(p0[1].add(off) as *const _));
                    t0_2 = _mm512_dpwssd_epi32(t0_2, w_eff, _mm512_loadu_si512(p0[2].add(off) as *const _));
                    t0_3 = _mm512_dpwssd_epi32(t0_3, w_eff, _mm512_loadu_si512(p0[3].add(off) as *const _));
                    t0_4 = _mm512_dpwssd_epi32(t0_4, w_eff, _mm512_loadu_si512(p0[4].add(off) as *const _));

                    t1_0 = _mm512_dpwssd_epi32(t1_0, w_eff, _mm512_loadu_si512(p1[0].add(off) as *const _));
                    t1_1 = _mm512_dpwssd_epi32(t1_1, w_eff, _mm512_loadu_si512(p1[1].add(off) as *const _));
                    t1_2 = _mm512_dpwssd_epi32(t1_2, w_eff, _mm512_loadu_si512(p1[2].add(off) as *const _));
                    t1_3 = _mm512_dpwssd_epi32(t1_3, w_eff, _mm512_loadu_si512(p1[3].add(off) as *const _));
                    t1_4 = _mm512_dpwssd_epi32(t1_4, w_eff, _mm512_loadu_si512(p1[4].add(off) as *const _));

                    t2_0 = _mm512_dpwssd_epi32(t2_0, w_eff, _mm512_loadu_si512(p2[0].add(off) as *const _));
                    t2_1 = _mm512_dpwssd_epi32(t2_1, w_eff, _mm512_loadu_si512(p2[1].add(off) as *const _));
                    t2_2 = _mm512_dpwssd_epi32(t2_2, w_eff, _mm512_loadu_si512(p2[2].add(off) as *const _));
                    t2_3 = _mm512_dpwssd_epi32(t2_3, w_eff, _mm512_loadu_si512(p2[3].add(off) as *const _));
                    t2_4 = _mm512_dpwssd_epi32(t2_4, w_eff, _mm512_loadu_si512(p2[4].add(off) as *const _));

                    t3_0 = _mm512_dpwssd_epi32(t3_0, w_eff, _mm512_loadu_si512(p3[0].add(off) as *const _));
                    t3_1 = _mm512_dpwssd_epi32(t3_1, w_eff, _mm512_loadu_si512(p3[1].add(off) as *const _));
                    t3_2 = _mm512_dpwssd_epi32(t3_2, w_eff, _mm512_loadu_si512(p3[2].add(off) as *const _));
                    t3_3 = _mm512_dpwssd_epi32(t3_3, w_eff, _mm512_loadu_si512(p3[3].add(off) as *const _));
                    t3_4 = _mm512_dpwssd_epi32(t3_4, w_eff, _mm512_loadu_si512(p3[4].add(off) as *const _));

                    wp = wp.add(64);
                    sp = sp.add(4);
                }
            }
            unsafe {
                out[r][0][0] += hsum_epi32_512_to_i64(t0_0);
                out[r][0][1] += hsum_epi32_512_to_i64(t0_1);
                out[r][0][2] += hsum_epi32_512_to_i64(t0_2);
                out[r][0][3] += hsum_epi32_512_to_i64(t0_3);
                out[r][0][4] += hsum_epi32_512_to_i64(t0_4);
                out[r][1][0] += hsum_epi32_512_to_i64(t1_0);
                out[r][1][1] += hsum_epi32_512_to_i64(t1_1);
                out[r][1][2] += hsum_epi32_512_to_i64(t1_2);
                out[r][1][3] += hsum_epi32_512_to_i64(t1_3);
                out[r][1][4] += hsum_epi32_512_to_i64(t1_4);
                out[r][2][0] += hsum_epi32_512_to_i64(t2_0);
                out[r][2][1] += hsum_epi32_512_to_i64(t2_1);
                out[r][2][2] += hsum_epi32_512_to_i64(t2_2);
                out[r][2][3] += hsum_epi32_512_to_i64(t2_3);
                out[r][2][4] += hsum_epi32_512_to_i64(t2_4);
                out[r][3][0] += hsum_epi32_512_to_i64(t3_0);
                out[r][3][1] += hsum_epi32_512_to_i64(t3_1);
                out[r][3][2] += hsum_epi32_512_to_i64(t3_2);
                out[r][3][3] += hsum_epi32_512_to_i64(t3_3);
                out[r][3][4] += hsum_epi32_512_to_i64(t3_4);
            }
        }
        g = g_end;
    }
    out
}

/// Zero-spill AVX-512 VNNI multi-token kernel (`1 row × 2 tokens × 5 limbs = 10` explicit ZMM
/// accumulators per pass — ZERO stack spills, unpacks `w_eff` ONCE for BOTH tokens!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw,avx512f")]
unsafe fn eval_band_4r_2t_avx512_vnni(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a0: [&[i16]; 5],
    a1: [&[i16]; 5],
) -> [[[i64; 5]; 2]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[[0i64; 5]; 2]; 4];
    let pa0 = a0[0].as_ptr();
    let pa1 = a0[1].as_ptr();
    let pa2 = a0[2].as_ptr();
    let pa3 = a0[3].as_ptr();
    let pa4 = a0[4].as_ptr();
    let pb0 = a1[0].as_ptr();
    let pb1 = a1[1].as_ptr();
    let pb2 = a1[2].as_ptr();
    let pb3 = a1[3].as_ptr();
    let pb4 = a1[4].as_ptr();

    let mut g = 0usize;
    while g < n_full_groups {
        let g_end = (g + 8).min(n_full_groups);
        for r in 0..4 {
            let mut t0_0 = _mm512_setzero_si512();
            let mut t0_1 = _mm512_setzero_si512();
            let mut t0_2 = _mm512_setzero_si512();
            let mut t0_3 = _mm512_setzero_si512();
            let mut t0_4 = _mm512_setzero_si512();
            let mut t1_0 = _mm512_setzero_si512();
            let mut t1_1 = _mm512_setzero_si512();
            let mut t1_2 = _mm512_setzero_si512();
            let mut t1_3 = _mm512_setzero_si512();
            let mut t1_4 = _mm512_setzero_si512();
            let mut wp = unsafe { panels.add(g * 64 + r * 16) };
            let mut sp = unsafe { scales.add(g * 4 + r) };
            for gg in g..g_end {
                let off = gg * 32;
                unsafe {
                    let mv = _mm512_set1_epi16(*sp as i16);
                    let raw = _mm_loadu_si128(wp as *const __m128i);
                    let b32 = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                        _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f),
                        1,
                    );
                    let w_eff = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(b32), bias8), mv);

                    t0_0 = _mm512_dpwssd_epi32(t0_0, w_eff, _mm512_loadu_si512(pa0.add(off) as *const _));
                    t0_1 = _mm512_dpwssd_epi32(t0_1, w_eff, _mm512_loadu_si512(pa1.add(off) as *const _));
                    t0_2 = _mm512_dpwssd_epi32(t0_2, w_eff, _mm512_loadu_si512(pa2.add(off) as *const _));
                    t0_3 = _mm512_dpwssd_epi32(t0_3, w_eff, _mm512_loadu_si512(pa3.add(off) as *const _));
                    t0_4 = _mm512_dpwssd_epi32(t0_4, w_eff, _mm512_loadu_si512(pa4.add(off) as *const _));

                    t1_0 = _mm512_dpwssd_epi32(t1_0, w_eff, _mm512_loadu_si512(pb0.add(off) as *const _));
                    t1_1 = _mm512_dpwssd_epi32(t1_1, w_eff, _mm512_loadu_si512(pb1.add(off) as *const _));
                    t1_2 = _mm512_dpwssd_epi32(t1_2, w_eff, _mm512_loadu_si512(pb2.add(off) as *const _));
                    t1_3 = _mm512_dpwssd_epi32(t1_3, w_eff, _mm512_loadu_si512(pb3.add(off) as *const _));
                    t1_4 = _mm512_dpwssd_epi32(t1_4, w_eff, _mm512_loadu_si512(pb4.add(off) as *const _));

                    wp = wp.add(64);
                    sp = sp.add(4);
                }
            }
            unsafe {
                out[r][0][0] += hsum_epi32_512_to_i64(t0_0);
                out[r][0][1] += hsum_epi32_512_to_i64(t0_1);
                out[r][0][2] += hsum_epi32_512_to_i64(t0_2);
                out[r][0][3] += hsum_epi32_512_to_i64(t0_3);
                out[r][0][4] += hsum_epi32_512_to_i64(t0_4);
                out[r][1][0] += hsum_epi32_512_to_i64(t1_0);
                out[r][1][1] += hsum_epi32_512_to_i64(t1_1);
                out[r][1][2] += hsum_epi32_512_to_i64(t1_2);
                out[r][1][3] += hsum_epi32_512_to_i64(t1_3);
                out[r][1][4] += hsum_epi32_512_to_i64(t1_4);
            }
        }
        g = g_end;
    }
    out
}

/// AVX-512BW fallback (non-VNNI AVX-512): exact 8-group `vpmaddwd + vpaddd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
unsafe fn eval_band_4r_1t_avx512_bw(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a: [&[i16]; 5],
) -> [[i64; 5]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm512_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[0i64; 5]; 4];
    let p = [a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr()];

    let mut g = 0usize;
    while g < n_full_groups {
        let g_end = (g + 8).min(n_full_groups);
        let mut acc = [[_mm512_setzero_si512(); 5]; 4];
        let mut wp = unsafe { panels.add(g * 64) };
        let mut sp = unsafe { scales.add(g * 4) };
        for gg in g..g_end {
            let off = gg * 32;
            unsafe {
                let x0 = _mm512_loadu_si512(p[0].add(off) as *const _);
                let x1 = _mm512_loadu_si512(p[1].add(off) as *const _);
                let x2 = _mm512_loadu_si512(p[2].add(off) as *const _);
                let x3 = _mm512_loadu_si512(p[3].add(off) as *const _);
                let x4 = _mm512_loadu_si512(p[4].add(off) as *const _);

                for r in 0..4 {
                    let mv = _mm512_set1_epi16(*sp.add(r) as i16);
                    let raw = _mm_loadu_si128(wp.add(r * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw, mask0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    let b32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                    let w_eff = _mm512_mullo_epi16(
                        _mm512_sub_epi16(_mm512_cvtepu8_epi16(b32), bias8),
                        mv,
                    );
                    acc[r][0] = _mm512_add_epi32(acc[r][0], _mm512_madd_epi16(w_eff, x0));
                    acc[r][1] = _mm512_add_epi32(acc[r][1], _mm512_madd_epi16(w_eff, x1));
                    acc[r][2] = _mm512_add_epi32(acc[r][2], _mm512_madd_epi16(w_eff, x2));
                    acc[r][3] = _mm512_add_epi32(acc[r][3], _mm512_madd_epi16(w_eff, x3));
                    acc[r][4] = _mm512_add_epi32(acc[r][4], _mm512_madd_epi16(w_eff, x4));
                }
                wp = wp.add(64);
                sp = sp.add(4);
            }
        }
        for r in 0..4 {
            for j in 0..5 {
                out[r][j] += unsafe { hsum_epi32_512_to_i64(acc[r][j]) };
            }
        }
        g = g_end;
    }
    out
}

/// AVX2 pure-integer 5-limb kernel (`4 rows × 1 token`, 2 rows per pass = 10 YMM `i32` accs,
/// accumulates 4 groups = 128 cols in `i32` with ZERO `f64`/`vcvtdq2pd`/`vextracti128`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_band_4r_1t_avx2(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a: [&[i16]; 5],
) -> [[i64; 5]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[0i64; 5]; 4];
    let p = [a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr()];

    for half in 0..2 {
        let r_base = half * 2;
        let mut g = 0usize;
        while g < n_full_groups {
            let g_end = (g + 4).min(n_full_groups);
            let mut acc = [[_mm256_setzero_si256(); 5]; 2];
            let mut wp = unsafe { panels.add(g * 64) };
            let mut sp = unsafe { scales.add(g * 4) };
            for gg in g..g_end {
                let off = gg * 32;
                unsafe {
                    for rr in 0..2 {
                        let r = r_base + rr;
                        let mv = _mm256_set1_epi16(*sp.add(r) as i16);
                        let raw = _mm_loadu_si128(wp.add(r * 16) as *const __m128i);
                        let w_lo = _mm256_mullo_epi16(
                            _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(raw, mask0f)), bias8),
                            mv,
                        );
                        let w_hi = _mm256_mullo_epi16(
                            _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f)),
                                bias8,
                            ),
                            mv,
                        );
                        for j in 0..5 {
                            let x_lo = _mm256_loadu_si256(p[j].add(off) as *const __m256i);
                            let x_hi = _mm256_loadu_si256(p[j].add(off + 16) as *const __m256i);
                            acc[rr][j] = _mm256_add_epi32(
                                acc[rr][j],
                                _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi)),
                            );
                        }
                    }
                    wp = wp.add(64);
                    sp = sp.add(4);
                }
            }
            for rr in 0..2 {
                for j in 0..5 {
                    out[r_base + rr][j] += unsafe { hsum_epi32_256_to_i64(acc[rr][j]) };
                }
            }
            g = g_end;
        }
    }
    out
}

/// AVX2 pure-integer multi-token kernel (`1 row × 2 tokens` per pass = 10 YMM `i32` accs,
/// unpacks & scales `w_lo`/`w_hi` ONCE for BOTH tokens!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_band_4r_2t_avx2(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a0: [&[i16]; 5],
    a1: [&[i16]; 5],
) -> [[[i64; 5]; 2]; 4] {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi16(Q4_NIBBLE_BIAS as i16);
    let mut out = [[[0i64; 5]; 2]; 4];
    let pa = [a0[0].as_ptr(), a0[1].as_ptr(), a0[2].as_ptr(), a0[3].as_ptr(), a0[4].as_ptr()];
    let pb = [a1[0].as_ptr(), a1[1].as_ptr(), a1[2].as_ptr(), a1[3].as_ptr(), a1[4].as_ptr()];

    for r in 0..4 {
        let mut g = 0usize;
        while g < n_full_groups {
            let g_end = (g + 4).min(n_full_groups);
            let mut acc = [[_mm256_setzero_si256(); 5]; 2];
            let mut wp = unsafe { panels.add(g * 64) };
            let mut sp = unsafe { scales.add(g * 4) };
            for gg in g..g_end {
                let off = gg * 32;
                unsafe {
                    let mv = _mm256_set1_epi16(*sp.add(r) as i16);
                    let raw = _mm_loadu_si128(wp.add(r * 16) as *const __m128i);
                    let w_lo = _mm256_mullo_epi16(
                        _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(raw, mask0f)), bias8),
                        mv,
                    );
                    let w_hi = _mm256_mullo_epi16(
                        _mm256_sub_epi16(
                            _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f)),
                            bias8,
                        ),
                        mv,
                    );
                    for j in 0..5 {
                        let xa_lo = _mm256_loadu_si256(pa[j].add(off) as *const __m256i);
                        let xa_hi = _mm256_loadu_si256(pa[j].add(off + 16) as *const __m256i);
                        acc[0][j] = _mm256_add_epi32(
                            acc[0][j],
                            _mm256_add_epi32(_mm256_madd_epi16(w_lo, xa_lo), _mm256_madd_epi16(w_hi, xa_hi)),
                        );

                        let xb_lo = _mm256_loadu_si256(pb[j].add(off) as *const __m256i);
                        let xb_hi = _mm256_loadu_si256(pb[j].add(off + 16) as *const __m256i);
                        acc[1][j] = _mm256_add_epi32(
                            acc[1][j],
                            _mm256_add_epi32(_mm256_madd_epi16(w_lo, xb_lo), _mm256_madd_epi16(w_hi, xb_hi)),
                        );
                    }
                    wp = wp.add(64);
                    sp = sp.add(4);
                }
            }
            for t in 0..2 {
                for j in 0..5 {
                    out[r][t][j] += unsafe { hsum_epi32_256_to_i64(acc[t][j]) };
                }
            }
            g = g_end;
        }
    }
    out
}

/// ARM64 NEON pure-integer 5-limb kernel (`vmlal_s16` + `vaddw_s32` -> `i64`).
#[cfg(target_arch = "aarch64")]
unsafe fn eval_band_4r_1t_neon(
    panels: *const u8,
    scales: *const u16,
    n_full_groups: usize,
    a: [&[i16]; 5],
) -> [[i64; 5]; 4] {
    use std::arch::aarch64::*;
    let (mask0f, bias8, mut acc) = unsafe {
        (
            vdupq_n_u8(0x0F),
            vdupq_n_s16(Q4_NIBBLE_BIAS as i16),
            [[vdupq_n_s64(0); 5]; 4],
        )
    };
    let mut wp = panels;
    let mut sp = scales;

    for g in 0..n_full_groups {
        let off = g * 32;
        unsafe {
            let mut xl = [[vdupq_n_s16(0); 4]; 5];
            for j in 0..5 {
                let p = a[j].as_ptr().add(off);
                xl[j][0] = vld1q_s16(p);
                xl[j][1] = vld1q_s16(p.add(8));
                xl[j][2] = vld1q_s16(p.add(16));
                xl[j][3] = vld1q_s16(p.add(24));
            }
            for r in 0..4 {
                let m = vdup_n_s32(*sp.add(r) as i32);
                let raw = vld1q_u8(wp.add(r * 16));
                let lo = vandq_u8(raw, mask0f);
                let hi = vshrq_n_u8::<4>(raw);
                let w0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo))), bias8);
                let w1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(lo)), bias8);
                let w2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi))), bias8);
                let w3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(hi)), bias8);
                for j in 0..5 {
                    let mut d = vmull_s16(vget_low_s16(w0), vget_low_s16(xl[j][0]));
                    d = vmlal_high_s16(d, w0, xl[j][0]);
                    d = vmlal_s16(d, vget_low_s16(w1), vget_low_s16(xl[j][1]));
                    d = vmlal_high_s16(d, w1, xl[j][1]);
                    d = vmlal_s16(d, vget_low_s16(w2), vget_low_s16(xl[j][2]));
                    d = vmlal_high_s16(d, w2, xl[j][2]);
                    d = vmlal_s16(d, vget_low_s16(w3), vget_low_s16(xl[j][3]));
                    d = vmlal_high_s16(d, w3, xl[j][3]);
                    acc[r][j] = vmlal_s32(acc[r][j], vget_low_s32(d), m);
                    acc[r][j] = vmlal_s32(acc[r][j], vget_high_s32(d), m);
                }
            }
            wp = wp.add(64);
            sp = sp.add(4);
        }
    }

    let mut out = [[0i64; 5]; 4];
    for r in 0..4 {
        for j in 0..5 {
            out[r][j] = unsafe { vaddvq_s64(acc[r][j]) };
        }
    }
    out
}

#[inline]
fn eval_band_4r_1t_packed(
    panels: &[u8],
    scales: &[u16],
    n_full_groups: usize,
    a: [&[i16]; 5],
) -> [[i64; 5]; 4] {
    if n_full_groups == 0 {
        return [[0i64; 5]; 4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { eval_band_4r_1t_avx512_vnni(panels.as_ptr(), scales.as_ptr(), n_full_groups, a) };
        }
        if has_avx512_bw() {
            return unsafe { eval_band_4r_1t_avx512_bw(panels.as_ptr(), scales.as_ptr(), n_full_groups, a) };
        }
        if has_avx2() {
            return unsafe { eval_band_4r_1t_avx2(panels.as_ptr(), scales.as_ptr(), n_full_groups, a) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { eval_band_4r_1t_neon(panels.as_ptr(), scales.as_ptr(), n_full_groups, a) };
    }
    #[allow(unreachable_code)]
    {
        let mut out = [[0i64; 5]; 4];
        for g in 0..n_full_groups {
            let off = g * 32;
            let pan = &panels[g * 64..(g + 1) * 64];
            for r in 0..4 {
                let m = scales[g * 4 + r] as i64;
                if m == 0 {
                    continue;
                }
                let row16 = &pan[r * 16..(r + 1) * 16];
                let mut acc = [0i32; 5];
                for k in 0..16 {
                    let byte = row16[k];
                    let q0 = ((byte & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i32;
                    let q1 = ((byte >> 4) as i8 - Q4_NIBBLE_BIAS) as i32;
                    for j in 0..5 {
                        acc[j] += q0 * (a[j][off + k] as i32) + q1 * (a[j][off + k + 16] as i32);
                    }
                }
                for j in 0..5 {
                    out[r][j] += m * (acc[j] as i64);
                }
            }
        }
        out
    }
}

#[inline]
fn eval_band_4r_4t_packed(
    panels: &[u8],
    scales: &[u16],
    n_full_groups: usize,
    a0: [&[i16]; 5],
    a1: [&[i16]; 5],
    a2: [&[i16]; 5],
    a3: [&[i16]; 5],
) -> [[[i64; 5]; 4]; 4] {
    if n_full_groups == 0 {
        return [[[0i64; 5]; 4]; 4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe {
                eval_band_4r_4t_avx512_vnni(panels.as_ptr(), scales.as_ptr(), n_full_groups, a0, a1, a2, a3)
            };
        }
    }
    let p01 = eval_band_4r_2t_packed(panels, scales, n_full_groups, a0, a1);
    let p23 = eval_band_4r_2t_packed(panels, scales, n_full_groups, a2, a3);
    let mut out = [[[0i64; 5]; 4]; 4];
    for r in 0..4 {
        out[r][0] = p01[r][0];
        out[r][1] = p01[r][1];
        out[r][2] = p23[r][0];
        out[r][3] = p23[r][1];
    }
    out
}

#[inline]
fn eval_band_4r_2t_packed(
    panels: &[u8],
    scales: &[u16],
    n_full_groups: usize,
    a0: [&[i16]; 5],
    a1: [&[i16]; 5],
) -> [[[i64; 5]; 2]; 4] {
    if n_full_groups == 0 {
        return [[[0i64; 5]; 2]; 4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe {
                eval_band_4r_2t_avx512_vnni(panels.as_ptr(), scales.as_ptr(), n_full_groups, a0, a1)
            };
        }
        if has_avx2() {
            return unsafe {
                eval_band_4r_2t_avx2(panels.as_ptr(), scales.as_ptr(), n_full_groups, a0, a1)
            };
        }
    }
    let s0 = eval_band_4r_1t_packed(panels, scales, n_full_groups, a0);
    let s1 = eval_band_4r_1t_packed(panels, scales, n_full_groups, a1);
    let mut out = [[[0i64; 5]; 2]; 4];
    for r in 0..4 {
        out[r][0] = s0[r];
        out[r][1] = s1[r];
    }
    out
}

fn eval_row_major_n1(
    cols: usize,
    n_groups: usize,
    scales_row: &[u16],
    packed_row: &[u8],
    a: [&[i16]; 5],
) -> u64 {
    let mut row_acc = [0i64; 5];
    for g in 0..n_groups {
        let m = scales_row[g] as i64;
        if m == 0 {
            continue;
        }
        let c0 = g * Q4_GROUP_SIZE;
        let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
        let mut g_acc = [0i32; 5];
        let mut c = c0;
        while c + 1 < c1 {
            let byte = packed_row[c / 2];
            let q0 = ((byte & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i32;
            let q1 = ((byte >> 4) as i8 - Q4_NIBBLE_BIAS) as i32;
            for j in 0..5 {
                g_acc[j] += q0 * (a[j][c] as i32) + q1 * (a[j][c + 1] as i32);
            }
            c += 2;
        }
        if c < c1 {
            let q0 = ((packed_row[c / 2] & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i32;
            for j in 0..5 {
                g_acc[j] += q0 * (a[j][c] as i32);
            }
        }
        for j in 0..5 {
            row_acc[j] += m * (g_acc[j] as i64);
        }
    }
    combine_limbs_5x12(row_acc)
}

pub fn apply_q4_row_block_n1(q: &Q4Matrix, r0: usize, chunk: &mut [u64], a: [&[i16]; 5]) {
    let nr = chunk.len();
    let cols = q.cols;
    let n_groups = q.n_groups;
    match &q.storage {
        Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            band_tail_cols,
            tail_row_scales,
            tail_row_packed,
        } => {
            let full_rows = (q.rows / 4) * 4;
            let n_full_groups = cols / 32;
            let full_cols = n_full_groups * 32;
            let tail_cols = cols - full_cols;
            let tcb = q4_row_packed_bytes(tail_cols);
            debug_assert_eq!(r0 % 4, 0);

            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let sc_base = rb * n_groups * 4;
                let pan_base = rb * n_full_groups * 64;
                let mut row_acc = eval_band_4r_1t_packed(
                    &band_panels[pan_base..],
                    &band_scales[sc_base..],
                    n_full_groups,
                    a,
                );
                if tail_cols > 0 {
                    for rr in 0..4 {
                        let m = band_scales[sc_base + n_full_groups * 4 + rr] as i64;
                        if m == 0 {
                            continue;
                        }
                        let row_tc = &band_tail_cols[(r0 + ri + rr) * tcb..];
                        let mut g_acc = [0i32; 5];
                        for tc in 0..tail_cols {
                            let qv = decode_nibble(row_tc[tc / 2], (tc & 1) == 1) as i32;
                            let c = full_cols + tc;
                            for j in 0..5 {
                                g_acc[j] += qv * (a[j][c] as i32);
                            }
                        }
                        for j in 0..5 {
                            row_acc[rr][j] += m * (g_acc[j] as i64);
                        }
                    }
                }
                for rr in 0..4 {
                    chunk[ri + rr] = add(chunk[ri + rr], combine_limbs_5x12(row_acc[rr]));
                }
                ri += 4;
            }
            let rb_tail = q4_row_packed_bytes(cols);
            while ri < nr {
                let tr = (r0 + ri) - full_rows;
                let v = eval_row_major_n1(
                    cols,
                    n_groups,
                    &tail_row_scales[tr * n_groups..(tr + 1) * n_groups],
                    &tail_row_packed[tr * rb_tail..(tr + 1) * rb_tail],
                    a,
                );
                chunk[ri] = add(chunk[ri], v);
                ri += 1;
            }
        }
        Q4Storage::RowMajor { scales, packed } => {
            let rb = q4_row_packed_bytes(cols);
            for ri in 0..nr {
                let r = r0 + ri;
                let v = eval_row_major_n1(
                    cols,
                    n_groups,
                    &scales[r * n_groups..(r + 1) * n_groups],
                    &packed[r * rb..(r + 1) * rb],
                    a,
                );
                chunk[ri] = add(chunk[ri], v);
            }
        }
    }

}

pub fn apply_q4_row_block_multi(
    q: &Q4Matrix,
    r0: usize,
    nr: usize,
    out_rn: &mut [u64],
    a_toks: &[[&[i16]; 5]],
) {
    let n = a_toks.len();
    if n == 1 {
        apply_q4_row_block_n1(q, r0, out_rn, a_toks[0]);
        return;
    }
    let cols = q.cols;
    let n_groups = q.n_groups;
    match &q.storage {
        Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            band_tail_cols,
            tail_row_scales,
            tail_row_packed,
        } => {
            let full_rows = (q.rows / 4) * 4;
            let n_full_groups = cols / 32;
            let full_cols = n_full_groups * 32;
            let tail_cols = cols - full_cols;
            let tcb = q4_row_packed_bytes(tail_cols);
            debug_assert_eq!(r0 % 4, 0);

            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let sc_base = rb * n_groups * 4;
                let pan_base = rb * n_full_groups * 64;
                let panels = &band_panels[pan_base..];
                let scales = &band_scales[sc_base..];

                let mut t = 0usize;
                while t + 4 <= n {
                    let mut acc = eval_band_4r_4t_packed(
                        panels,
                        scales,
                        n_full_groups,
                        a_toks[t],
                        a_toks[t + 1],
                        a_toks[t + 2],
                        a_toks[t + 3],
                    );
                    if tail_cols > 0 {
                        for rr in 0..4 {
                            let m = scales[n_full_groups * 4 + rr] as i64;
                            if m == 0 {
                                continue;
                            }
                            let row_tc = &band_tail_cols[(r0 + ri + rr) * tcb..];
                            for dt in 0..4 {
                                let mut g_acc = [0i32; 5];
                                for tc in 0..tail_cols {
                                    let qv = decode_nibble(row_tc[tc / 2], (tc & 1) == 1) as i32;
                                    let c = full_cols + tc;
                                    for j in 0..5 {
                                        g_acc[j] += qv * (a_toks[t + dt][j][c] as i32);
                                    }
                                }
                                for j in 0..5 {
                                    acc[rr][dt][j] += m * (g_acc[j] as i64);
                                }
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        for dt in 0..4 {
                            out_rn[base + t + dt] =
                                add(out_rn[base + t + dt], combine_limbs_5x12(acc[rr][dt]));
                        }
                    }
                    t += 4;
                }
                while t + 2 <= n {
                    let mut acc = eval_band_4r_2t_packed(
                        panels,
                        scales,
                        n_full_groups,
                        a_toks[t],
                        a_toks[t + 1],
                    );
                    if tail_cols > 0 {
                        for rr in 0..4 {
                            let m = scales[n_full_groups * 4 + rr] as i64;
                            if m == 0 {
                                continue;
                            }
                            let row_tc = &band_tail_cols[(r0 + ri + rr) * tcb..];
                            for dt in 0..2 {
                                let mut g_acc = [0i32; 5];
                                for tc in 0..tail_cols {
                                    let qv = decode_nibble(row_tc[tc / 2], (tc & 1) == 1) as i32;
                                    let c = full_cols + tc;
                                    for j in 0..5 {
                                        g_acc[j] += qv * (a_toks[t + dt][j][c] as i32);
                                    }
                                }
                                for j in 0..5 {
                                    acc[rr][dt][j] += m * (g_acc[j] as i64);
                                }
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        out_rn[base + t] = add(out_rn[base + t], combine_limbs_5x12(acc[rr][0]));
                        out_rn[base + t + 1] = add(out_rn[base + t + 1], combine_limbs_5x12(acc[rr][1]));
                    }
                    t += 2;
                }
                if t < n {
                    let mut acc = eval_band_4r_1t_packed(panels, scales, n_full_groups, a_toks[t]);
                    if tail_cols > 0 {
                        for rr in 0..4 {
                            let m = scales[n_full_groups * 4 + rr] as i64;
                            if m == 0 {
                                continue;
                            }
                            let row_tc = &band_tail_cols[(r0 + ri + rr) * tcb..];
                            let mut g_acc = [0i32; 5];
                            for tc in 0..tail_cols {
                                let qv = decode_nibble(row_tc[tc / 2], (tc & 1) == 1) as i32;
                                let c = full_cols + tc;
                                for j in 0..5 {
                                    g_acc[j] += qv * (a_toks[t][j][c] as i32);
                                }
                            }
                            for j in 0..5 {
                                acc[rr][j] += m * (g_acc[j] as i64);
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        out_rn[base + t] = add(out_rn[base + t], combine_limbs_5x12(acc[rr]));
                    }
                }
                ri += 4;
            }
            let rb_tail = q4_row_packed_bytes(cols);
            while ri < nr {
                let tr = (r0 + ri) - full_rows;
                let sc_row = &tail_row_scales[tr * n_groups..(tr + 1) * n_groups];
                let pk_row = &tail_row_packed[tr * rb_tail..(tr + 1) * rb_tail];
                for t in 0..n {
                    let v = eval_row_major_n1(cols, n_groups, sc_row, pk_row, a_toks[t]);
                    out_rn[ri * n + t] = add(out_rn[ri * n + t], v);
                }
                ri += 1;
            }
        }
        Q4Storage::RowMajor { scales, packed } => {
            let rb = q4_row_packed_bytes(cols);
            for ri in 0..nr {
                let r = r0 + ri;
                let sc_row = &scales[r * n_groups..(r + 1) * n_groups];
                let pk_row = &packed[r * rb..(r + 1) * rb];
                for t in 0..n {
                    let v = eval_row_major_n1(cols, n_groups, sc_row, pk_row, a_toks[t]);
                    out_rn[ri * n + t] = add(out_rn[ri * n + t], v);
                }
            }
        }
    }

}

pub fn apply_regions_q4(
    regions: &[(&Q4Matrix, [usize; 2], [usize; 2])],
    rows: usize,
    cols: usize,
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(s.len() == n * cols, "apply_regions_q4: share size mismatch");
    if regions.is_empty() || rows == 0 || n == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    let limbs = split_limbs_5x12(s);
    use rayon::prelude::*;

    if regions.iter().all(|(_, rw, _)| *rw == [0, rows]) {
        if n == 1 {
            let mut out = vec![0u64; rows];
            out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
                let r0 = bi * 64;
                for &(q, _, [c0, c1]) in regions {
                    let a = [
                        &limbs[0][c0..c1],
                        &limbs[1][c0..c1],
                        &limbs[2][c0..c1],
                        &limbs[3][c0..c1],
                        &limbs[4][c0..c1],
                    ];
                    apply_q4_row_block_n1(q, r0, chunk, a);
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
                let mut a_toks: Vec<[&[i16]; 5]> = Vec::with_capacity(n);
                for &(q, _, [c0, c1]) in regions {
                    a_toks.clear();
                    for t in 0..n {
                        let base = t * cols;
                        a_toks.push([
                            &limbs[0][base + c0..base + c1],
                            &limbs[1][base + c0..base + c1],
                            &limbs[2][base + c0..base + c1],
                            &limbs[3][base + c0..base + c1],
                            &limbs[4][base + c0..base + c1],
                        ]);
                    }
                    apply_q4_row_block_multi(q, r0, nr, chunk, &a_toks);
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

    if regions.iter().all(|(_, _, cw)| *cw == [0, cols]) {
        let mut sorted: Vec<(&Q4Matrix, usize, usize)> =
            regions.iter().map(|&(q, [r0, r1], _)| (q, r0, r1)).collect();
        sorted.sort_by_key(|x| x.1);
        let disjoint = sorted.windows(2).all(|w| w[0].2 <= w[1].1)
            && sorted.last().is_none_or(|x| x.2 <= rows);
        if disjoint {
            if n == 1 {
                let a = [
                    limbs[0].as_slice(),
                    limbs[1].as_slice(),
                    limbs[2].as_slice(),
                    limbs[3].as_slice(),
                    limbs[4].as_slice(),
                ];
                let mut out = vec![0u64; rows];
                let mut tasks: Vec<(&Q4Matrix, usize, &mut [u64])> = Vec::new();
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
                    apply_q4_row_block_n1(q, local_r, chunk, a);
                });
                return Ok(out);
            }
            let a_toks: Vec<[&[i16]; 5]> = (0..n)
                .map(|t| {
                    let off = t * cols;
                    [
                        &limbs[0][off..off + cols],
                        &limbs[1][off..off + cols],
                        &limbs[2][off..off + cols],
                        &limbs[3][off..off + cols],
                        &limbs[4][off..off + cols],
                    ]
                })
                .collect();
            let mut row_major = vec![0u64; rows * n];
            let mut tasks: Vec<(&Q4Matrix, usize, usize, &mut [u64])> = Vec::new();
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
                apply_q4_row_block_multi(q, local_r, nr, chunk, &a_toks);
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

    let mut out = vec![0u64; n * rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let rr = r1 - r0;
        let sub: Vec<u64> = if c0 == 0 && c1 == cols {
            s.to_vec()
        } else {
            (0..n).flat_map(|t| s[t * cols + c0..t * cols + c1].iter().copied()).collect()
        };
        let y = q.apply(&sub, n)?;
        for t in 0..n {
            for j in 0..rr {
                let o = &mut out[t * rows + r0 + j];
                *o = add(*o, y[t * rr + j]);
            }
        }
    }
    Ok(out)
}

/// Evaluate a single arbitrary row `r` of a `Q4Matrix` (RowMajor or Packed4x32) across
/// all columns `0..q.cols`, exact mod `P`. Used only for <=3 unaligned edge rows when a
/// sparse row range does not start/end on a 4-row `Packed4x32` band boundary.
#[inline]
fn eval_q4_single_row_n1(q: &Q4Matrix, r: usize, a: [&[i16]; 5]) -> u64 {
    let cols = q.cols;
    let n_groups = q.n_groups;
    match &q.storage {
        Q4Storage::RowMajor { scales, packed } => {
            let rb = q4_row_packed_bytes(cols);
            eval_row_major_n1(
                cols,
                n_groups,
                &scales[r * n_groups..(r + 1) * n_groups],
                &packed[r * rb..(r + 1) * rb],
                a,
            )
        }
        Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            band_tail_cols,
            tail_row_scales,
            tail_row_packed,
        } => {
            let full_rows = (q.rows / 4) * 4;
            if r >= full_rows {
                let tr = r - full_rows;
                let rb_tail = q4_row_packed_bytes(cols);
                return eval_row_major_n1(
                    cols,
                    n_groups,
                    &tail_row_scales[tr * n_groups..(tr + 1) * n_groups],
                    &tail_row_packed[tr * rb_tail..(tr + 1) * rb_tail],
                    a,
                );
            }
            let rb = r / 4;
            let rr = r % 4;
            let n_full_groups = cols / 32;
            let full_cols = n_full_groups * 32;
            let tail_cols = cols - full_cols;
            let sc_base = rb * n_groups * 4;
            let pan_base = rb * n_full_groups * 64;
            let mut row_acc = [0i64; 5];
            for g in 0..n_full_groups {
                let m = band_scales[sc_base + g * 4 + rr] as i64;
                if m == 0 {
                    continue;
                }
                let p16 = &band_panels[pan_base + g * 64 + rr * 16..pan_base + g * 64 + (rr + 1) * 16];
                let c0 = g * 32;
                let mut g_acc = [0i32; 5];
                for k in 0..16 {
                    let b = p16[k];
                    let q0 = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i32;
                    let q1 = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as i32;
                    for j in 0..5 {
                        g_acc[j] += q0 * (a[j][c0 + k] as i32) + q1 * (a[j][c0 + k + 16] as i32);
                    }
                }
                for j in 0..5 {
                    row_acc[j] += m * (g_acc[j] as i64);
                }
            }
            if tail_cols > 0 {
                let m = band_scales[sc_base + n_full_groups * 4 + rr] as i64;
                if m != 0 {
                    let tcb = q4_row_packed_bytes(tail_cols);
                    let row_tc = &band_tail_cols[r * tcb..];
                    let mut g_acc = [0i32; 5];
                    for tc in 0..tail_cols {
                        let qv = decode_nibble(row_tc[tc / 2], (tc & 1) == 1) as i32;
                        let c = full_cols + tc;
                        for j in 0..5 {
                            g_acc[j] += qv * (a[j][c] as i32);
                        }
                    }
                    for j in 0..5 {
                        row_acc[j] += m * (g_acc[j] as i64);
                    }
                }
            }
            combine_limbs_5x12(row_acc)
        }
    }

}

/// Evaluate an arbitrary local row interval `[local_lo .. local_lo + chunk.len())` of `q`,
/// using the zero-spill AVX-512 VNNI / AVX2 / NEON 4-row band kernel for all aligned interior
/// bands and `eval_q4_single_row_n1` for the <=3 leading/trailing unaligned edge rows.
fn apply_q4_arbitrary_row_range_n1(q: &Q4Matrix, local_lo: usize, chunk: &mut [u64], a: [&[i16]; 5]) {
    let nr = chunk.len();
    if nr == 0 {
        return;
    }
    if !matches!(q.storage, Q4Storage::Packed4x32 { .. }) {
        apply_q4_row_block_n1(q, local_lo, chunk, a);
        return;
    }
    let full_rows = (q.rows / 4) * 4;
    let lead = ((4 - (local_lo % 4)) % 4).min(nr);
    for i in 0..lead {
        let v = eval_q4_single_row_n1(q, local_lo + i, a);
        chunk[i] = add(chunk[i], v);
    }
    let mid_start = local_lo + lead;
    let mid_avail = nr - lead;
    let mid_end_full = (mid_start + mid_avail).min(full_rows);
    let mid_aligned = if mid_end_full > mid_start {
        ((mid_end_full - mid_start) / 4) * 4
    } else {
        0
    };
    if mid_aligned > 0 {
        apply_q4_row_block_n1(q, mid_start, &mut chunk[lead..lead + mid_aligned], a);
    }
    for i in (lead + mid_aligned)..nr {
        let v = eval_q4_single_row_n1(q, local_lo + i, a);
        chunk[i] = add(chunk[i], v);
    }
}

fn apply_q4_arbitrary_row_range_multi(
    q: &Q4Matrix,
    local_lo: usize,
    nr: usize,
    out_rn: &mut [u64],
    a_toks: &[[&[i16]; 5]],
) {
    let n = a_toks.len();
    if nr == 0 || n == 0 {
        return;
    }
    if n == 1 {
        apply_q4_arbitrary_row_range_n1(q, local_lo, out_rn, a_toks[0]);
        return;
    }
    if !matches!(q.storage, Q4Storage::Packed4x32 { .. }) {
        apply_q4_row_block_multi(q, local_lo, nr, out_rn, a_toks);
        return;
    }
    let full_rows = (q.rows / 4) * 4;
    let lead = ((4 - (local_lo % 4)) % 4).min(nr);
    for i in 0..lead {
        for t in 0..n {
            let v = eval_q4_single_row_n1(q, local_lo + i, a_toks[t]);
            out_rn[i * n + t] = add(out_rn[i * n + t], v);
        }
    }
    let mid_start = local_lo + lead;
    let mid_avail = nr - lead;
    let mid_end_full = (mid_start + mid_avail).min(full_rows);
    let mid_aligned = if mid_end_full > mid_start {
        ((mid_end_full - mid_start) / 4) * 4
    } else {
        0
    };
    if mid_aligned > 0 {
        apply_q4_row_block_multi(
            q,
            mid_start,
            mid_aligned,
            &mut out_rn[lead * n..(lead + mid_aligned) * n],
            a_toks,
        );
    }
    for i in (lead + mid_aligned)..nr {
        for t in 0..n {
            let v = eval_q4_single_row_n1(q, local_lo + i, a_toks[t]);
            out_rn[i * n + t] = add(out_rn[i * n + t], v);
        }
    }

}

/// Sparse row-filtered `q4_g32` region evaluation (e.g., active MoE experts' `gate_proj` + `up_proj`).
///
/// `row_ranges` must be sorted, disjoint, non-empty `[a0, a1)` intervals within `0..total_rows`.
/// Returns compact token-major `[n × active_rows]` outputs (`active_rows = sum(a1 - a0)`),
/// never reading or multiplying any unselected rows!
pub fn apply_regions_q4_rows(
    regions: &[(&Q4Matrix, [usize; 2], [usize; 2])],
    total_rows: usize,
    cols: usize,
    row_ranges: &[[usize; 2]],
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(s.len() == n * cols, "apply_regions_q4_rows: share size mismatch");
    let mut active_rows = 0usize;
    let mut range_offsets = Vec::with_capacity(row_ranges.len());
    let mut prev_end = 0usize;
    for &[a0, a1] in row_ranges {
        ensure!(a0 < a1 && a1 <= total_rows && a0 >= prev_end, "apply_regions_q4_rows: bad row ranges");
        range_offsets.push(active_rows);
        active_rows += a1 - a0;
        prev_end = a1;
    }
    if active_rows == 0 || regions.is_empty() || n == 0 {
        return Ok(vec![0u64; n * active_rows]);
    }

    let limbs = split_limbs_5x12(s);
    use rayon::prelude::*;

    // Fast path: all overlapping regions span full columns [0, cols] and have disjoint row intervals
    // (100% true for all row-split `gu` shards in Latent0).
    let all_full_cols = regions.iter().all(|(_, _, cw)| *cw == [0, cols]);
    if all_full_cols {
        // Build flat list of disjoint output chunks `(q, local_lo, dst_off, len)` in ascending `dst_off`.
        let mut pieces: Vec<(&Q4Matrix, usize, usize, usize)> = Vec::new();
        for (ri, &[a0, a1]) in row_ranges.iter().enumerate() {
            let dst_base = range_offsets[ri];
            for &(q, [r0, r1], _) in regions {
                let ov0 = a0.max(r0);
                let ov1 = a1.min(r1);
                if ov0 < ov1 {
                    pieces.push((q, ov0 - r0, dst_base + (ov0 - a0), ov1 - ov0));
                }
            }
        }
        pieces.sort_by_key(|x| x.2);
        let disjoint = pieces.windows(2).all(|w| w[0].2 + w[0].3 <= w[1].2);
        if disjoint {
            if n == 1 {
                let a = [
                    limbs[0].as_slice(),
                    limbs[1].as_slice(),
                    limbs[2].as_slice(),
                    limbs[3].as_slice(),
                    limbs[4].as_slice(),
                ];
                let mut out = vec![0u64; active_rows];
                let mut tasks: Vec<(&Q4Matrix, usize, &mut [u64])> = Vec::new();
                let mut rest: &mut [u64] = &mut out[..];
                let mut cursor = 0usize;
                for (q, local_lo, dst_off, len) in pieces {
                    if dst_off > cursor {
                        let (_, after) = rest.split_at_mut(dst_off - cursor);
                        rest = after;
                    }
                    let (mut slice, after) = rest.split_at_mut(len);
                    rest = after;
                    cursor = dst_off + len;
                    let mut loc = local_lo;
                    // Split into 64-row chunks (aligning internal splits to 4-row boundaries).
                    while !slice.is_empty() {
                        let take = if slice.len() <= 64 {
                            slice.len()
                        } else {
                            let rem = (4 - (loc % 4)) % 4;
                            (64 - rem).max(4).min(slice.len())
                        };
                        let (chunk, tail) = slice.split_at_mut(take);
                        tasks.push((q, loc, chunk));
                        loc += take;
                        slice = tail;
                    }
                }
                tasks.into_par_iter().for_each(|(q, loc, chunk)| {
                    apply_q4_arbitrary_row_range_n1(q, loc, chunk, a);
                });
                return Ok(out);
            }

            let a_toks: Vec<[&[i16]; 5]> = (0..n)
                .map(|t| {
                    let off = t * cols;
                    [
                        &limbs[0][off..off + cols],
                        &limbs[1][off..off + cols],
                        &limbs[2][off..off + cols],
                        &limbs[3][off..off + cols],
                        &limbs[4][off..off + cols],
                    ]
                })
                .collect();
            let mut row_major = vec![0u64; active_rows * n];
            let mut tasks: Vec<(&Q4Matrix, usize, usize, &mut [u64])> = Vec::new();
            let mut rest: &mut [u64] = &mut row_major[..];
            let mut cursor = 0usize;
            for (q, local_lo, dst_off, len) in pieces {
                if dst_off > cursor {
                    let (_, after) = rest.split_at_mut((dst_off - cursor) * n);
                    rest = after;
                }
                let (mut slice, after) = rest.split_at_mut(len * n);
                rest = after;
                cursor = dst_off + len;
                let mut loc = local_lo;
                while !slice.is_empty() {
                    let avail = slice.len() / n;
                    let take = if avail <= 64 {
                        avail
                    } else {
                        let rem = (4 - (loc % 4)) % 4;
                        (64 - rem).max(4).min(avail)
                    };
                    let (chunk, tail) = slice.split_at_mut(take * n);
                    tasks.push((q, loc, take, chunk));
                    loc += take;
                    slice = tail;
                }
            }
            tasks.into_par_iter().for_each(|(q, loc, nr, chunk)| {
                apply_q4_arbitrary_row_range_multi(q, loc, nr, chunk, &a_toks);
            });
            let mut out = vec![0u64; n * active_rows];
            for r in 0..active_rows {
                let row = &row_major[r * n..(r + 1) * n];
                for t in 0..n {
                    out[t * active_rows + r] = row[t];
                }
            }
            return Ok(out);
        }
    }

    // General fallback (2D tiled shards with both row and column splits).
    let mut out = vec![0u64; n * active_rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let mut sub_limbs: Vec<[Vec<i16>; 5]> = Vec::with_capacity(n);
        for t in 0..n {
            let base = t * cols;
            sub_limbs.push([
                limbs[0][base + c0..base + c1].to_vec(),
                limbs[1][base + c0..base + c1].to_vec(),
                limbs[2][base + c0..base + c1].to_vec(),
                limbs[3][base + c0..base + c1].to_vec(),
                limbs[4][base + c0..base + c1].to_vec(),
            ]);
        }
        let a_toks: Vec<[&[i16]; 5]> = sub_limbs
            .iter()
            .map(|l| [l[0].as_slice(), l[1].as_slice(), l[2].as_slice(), l[3].as_slice(), l[4].as_slice()])
            .collect();
        for (ri, &[a0, a1]) in row_ranges.iter().enumerate() {
            let ov0 = a0.max(r0);
            let ov1 = a1.min(r1);
            if ov0 >= ov1 {
                continue;
            }
            let len = ov1 - ov0;
            let dst_off = range_offsets[ri] + (ov0 - a0);
            let mut tmp = vec![0u64; len * n];
            apply_q4_arbitrary_row_range_multi(q, ov0 - r0, len, &mut tmp, &a_toks);
            for j in 0..len {
                for t in 0..n {
                    let o = &mut out[t * active_rows + dst_off + j];
                    *o = add(*o, tmp[j * n + t]);
                }
            }
        }
    }
    Ok(out)
}

/// Evaluate a row block `[r0 .. r0 + chunk.len())` of `q` over ONLY the selected column slices
/// `col_slices = &[(local_c0, local_c1, compact_src_off)]`, exact mod `P`.
/// When all column slices are 32-col `Q4_GROUP_SIZE` aligned (true for Qwen3-30B-A3B `ei=768`,
/// DeepSeek, GLM4, GraniteMoE), jumps directly into `Packed4x32` group panels using the exact
/// zero-spill AVX-512 VNNI / AVX-512BW / AVX2 / NEON kernels!
fn apply_q4_row_block_col_slices_n1(
    q: &Q4Matrix,
    r0: usize,
    chunk: &mut [u64],
    col_slices: &[(usize, usize, usize)],
    a_compact: [&[i16]; 5],
) {
    let nr = chunk.len();
    if nr == 0 || col_slices.is_empty() {
        return;
    }
    let all_g32_aligned = col_slices.iter().all(|&(c0, c1, _)| c0 % 32 == 0 && c1 % 32 == 0);
    if all_g32_aligned {
        if let Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            tail_row_scales,
            tail_row_packed,
            ..
        } = &q.storage
        {
            let full_rows = (q.rows / 4) * 4;
            let n_groups = q.n_groups;
            let n_full_groups = q.cols / 32;
            debug_assert_eq!(r0 % 4, 0);

            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let sc_base = rb * n_groups * 4;
                let pan_base = rb * n_full_groups * 64;
                let mut total_acc = [[0i64; 5]; 4];
                for &(lc0, lc1, src_off) in col_slices {
                    let g0 = lc0 / 32;
                    let ng = (lc1 - lc0) / 32;
                    let len = lc1 - lc0;
                    let a_sub = [
                        &a_compact[0][src_off..src_off + len],
                        &a_compact[1][src_off..src_off + len],
                        &a_compact[2][src_off..src_off + len],
                        &a_compact[3][src_off..src_off + len],
                        &a_compact[4][src_off..src_off + len],
                    ];
                    let part = eval_band_4r_1t_packed(
                        &band_panels[pan_base + g0 * 64..],
                        &band_scales[sc_base + g0 * 4..],
                        ng,
                        a_sub,
                    );
                    for rr in 0..4 {
                        for j in 0..5 {
                            total_acc[rr][j] += part[rr][j];
                        }
                    }
                }
                for rr in 0..4 {
                    chunk[ri + rr] = add(chunk[ri + rr], combine_limbs_5x12(total_acc[rr]));
                }
                ri += 4;
            }
            let rb_tail = q4_row_packed_bytes(q.cols);
            while ri < nr {
                let tr = (r0 + ri) - full_rows;
                let sc_row = &tail_row_scales[tr * n_groups..(tr + 1) * n_groups];
                let pk_row = &tail_row_packed[tr * rb_tail..(tr + 1) * rb_tail];
                let mut row_acc = [0i64; 5];
                for &(lc0, lc1, src_off) in col_slices {
                    let g0 = lc0 / 32;
                    let g1 = lc1 / 32;
                    for g in g0..g1 {
                        let m = sc_row[g] as i64;
                        if m == 0 {
                            continue;
                        }
                        let c_off = src_off + (g - g0) * 32;
                        let pk = &pk_row[g * 16..];
                        let mut g_acc = [0i32; 5];
                        for k in 0..16 {
                            let b = pk[k];
                            let q0 = ((b & 0x0F) as i8 - Q4_NIBBLE_BIAS) as i32;
                            let q1 = ((b >> 4) as i8 - Q4_NIBBLE_BIAS) as i32;
                            for j in 0..5 {
                                g_acc[j] += q0 * (a_compact[j][c_off + 2 * k] as i32)
                                    + q1 * (a_compact[j][c_off + 2 * k + 1] as i32);
                            }
                        }
                        for j in 0..5 {
                            row_acc[j] += m * (g_acc[j] as i64);
                        }
                    }
                }
                chunk[ri] = add(chunk[ri], combine_limbs_5x12(row_acc));
                ri += 1;
            }
            return;
        }
    }

    // General exact fallback (RowMajor or odd non-32-aligned expert widths).
    for ri in 0..nr {
        let r = r0 + ri;
        let mut row_acc = [0i64; 5];
        for &(lc0, lc1, src_off) in col_slices {
            let mut c = lc0;
            while c < lc1 {
                let g = c / Q4_GROUP_SIZE;
                let g_end = ((g + 1) * Q4_GROUP_SIZE).min(lc1);
                let m = q.group_scale(r, g) as i64;
                if m != 0 {
                    let mut g_acc = [0i32; 5];
                    for cc in c..g_end {
                        let qv = q.get_q(r, cc) as i32;
                        let idx = src_off + (cc - lc0);
                        for j in 0..5 {
                            g_acc[j] += qv * (a_compact[j][idx] as i32);
                        }
                    }
                    for j in 0..5 {
                        row_acc[j] += m * (g_acc[j] as i64);
                    }
                }
                c = g_end;
            }
        }
        chunk[ri] = add(chunk[ri], combine_limbs_5x12(row_acc));
    }
}

fn apply_q4_row_block_col_slices_multi(
    q: &Q4Matrix,
    r0: usize,
    nr: usize,
    out_rn: &mut [u64],
    col_slices: &[(usize, usize, usize)],
    a_toks: &[[&[i16]; 5]],
) {
    let n = a_toks.len();
    if nr == 0 || n == 0 || col_slices.is_empty() {
        return;
    }
    if n == 1 {
        apply_q4_row_block_col_slices_n1(q, r0, out_rn, col_slices, a_toks[0]);
        return;
    }
    let all_g32_aligned = col_slices.iter().all(|&(c0, c1, _)| c0 % 32 == 0 && c1 % 32 == 0);
    if all_g32_aligned {
        if let Q4Storage::Packed4x32 {
            band_scales,
            band_panels,
            ..
        } = &q.storage
        {
            let full_rows = (q.rows / 4) * 4;
            let n_groups = q.n_groups;
            let n_full_groups = q.cols / 32;
            debug_assert_eq!(r0 % 4, 0);

            let mut ri = 0usize;
            while ri + 4 <= nr && r0 + ri + 4 <= full_rows {
                let rb = (r0 + ri) / 4;
                let sc_base = rb * n_groups * 4;
                let pan_base = rb * n_full_groups * 64;

                let mut t = 0usize;
                while t + 4 <= n {
                    let mut total_acc = [[[0i64; 5]; 4]; 4];
                    for &(lc0, lc1, src_off) in col_slices {
                        let g0 = lc0 / 32;
                        let ng = (lc1 - lc0) / 32;
                        let len = lc1 - lc0;
                        let slice4 = |tok: usize| -> [&[i16]; 5] {
                            [
                                &a_toks[tok][0][src_off..src_off + len],
                                &a_toks[tok][1][src_off..src_off + len],
                                &a_toks[tok][2][src_off..src_off + len],
                                &a_toks[tok][3][src_off..src_off + len],
                                &a_toks[tok][4][src_off..src_off + len],
                            ]
                        };
                        let part = eval_band_4r_4t_packed(
                            &band_panels[pan_base + g0 * 64..],
                            &band_scales[sc_base + g0 * 4..],
                            ng,
                            slice4(t),
                            slice4(t + 1),
                            slice4(t + 2),
                            slice4(t + 3),
                        );
                        for rr in 0..4 {
                            for dt in 0..4 {
                                for j in 0..5 {
                                    total_acc[rr][dt][j] += part[rr][dt][j];
                                }
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        for dt in 0..4 {
                            out_rn[base + t + dt] =
                                add(out_rn[base + t + dt], combine_limbs_5x12(total_acc[rr][dt]));
                        }
                    }
                    t += 4;
                }
                while t + 2 <= n {
                    let mut total_acc = [[[0i64; 5]; 2]; 4];
                    for &(lc0, lc1, src_off) in col_slices {
                        let g0 = lc0 / 32;
                        let ng = (lc1 - lc0) / 32;
                        let len = lc1 - lc0;
                        let a0 = [
                            &a_toks[t][0][src_off..src_off + len],
                            &a_toks[t][1][src_off..src_off + len],
                            &a_toks[t][2][src_off..src_off + len],
                            &a_toks[t][3][src_off..src_off + len],
                            &a_toks[t][4][src_off..src_off + len],
                        ];
                        let a1 = [
                            &a_toks[t + 1][0][src_off..src_off + len],
                            &a_toks[t + 1][1][src_off..src_off + len],
                            &a_toks[t + 1][2][src_off..src_off + len],
                            &a_toks[t + 1][3][src_off..src_off + len],
                            &a_toks[t + 1][4][src_off..src_off + len],
                        ];
                        let part = eval_band_4r_2t_packed(
                            &band_panels[pan_base + g0 * 64..],
                            &band_scales[sc_base + g0 * 4..],
                            ng,
                            a0,
                            a1,
                        );
                        for rr in 0..4 {
                            for dt in 0..2 {
                                for j in 0..5 {
                                    total_acc[rr][dt][j] += part[rr][dt][j];
                                }
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        out_rn[base + t] = add(out_rn[base + t], combine_limbs_5x12(total_acc[rr][0]));
                        out_rn[base + t + 1] = add(out_rn[base + t + 1], combine_limbs_5x12(total_acc[rr][1]));
                    }
                    t += 2;
                }
                if t < n {
                    let mut total_acc = [[0i64; 5]; 4];
                    for &(lc0, lc1, src_off) in col_slices {
                        let g0 = lc0 / 32;
                        let ng = (lc1 - lc0) / 32;
                        let len = lc1 - lc0;
                        let a0 = [
                            &a_toks[t][0][src_off..src_off + len],
                            &a_toks[t][1][src_off..src_off + len],
                            &a_toks[t][2][src_off..src_off + len],
                            &a_toks[t][3][src_off..src_off + len],
                            &a_toks[t][4][src_off..src_off + len],
                        ];
                        let part = eval_band_4r_1t_packed(
                            &band_panels[pan_base + g0 * 64..],
                            &band_scales[sc_base + g0 * 4..],
                            ng,
                            a0,
                        );
                        for rr in 0..4 {
                            for j in 0..5 {
                                total_acc[rr][j] += part[rr][j];
                            }
                        }
                    }
                    for rr in 0..4 {
                        let base = (ri + rr) * n;
                        out_rn[base + t] = add(out_rn[base + t], combine_limbs_5x12(total_acc[rr]));
                    }
                }
                ri += 4;
            }
            if ri < nr {
                for t in 0..n {
                    let mut single = vec![0u64; nr - ri];
                    apply_q4_row_block_col_slices_n1(q, r0 + ri, &mut single, col_slices, a_toks[t]);
                    for j in 0..(nr - ri) {
                        out_rn[(ri + j) * n + t] = add(out_rn[(ri + j) * n + t], single[j]);
                    }
                }
            }
            return;
        }
    }

    for t in 0..n {
        let mut single = vec![0u64; nr];
        apply_q4_row_block_col_slices_n1(q, r0, &mut single, col_slices, a_toks[t]);
        for j in 0..nr {
            out_rn[j * n + t] = add(out_rn[j * n + t], single[j]);
        }
    }

}

/// Sparse column-filtered `q4_g32` region evaluation (e.g., active MoE experts' `down_proj`).
///
/// `col_ranges` must be sorted, disjoint, non-empty `[b0, b1)` intervals within `0..total_cols`.
/// `s_compact` has compact token-major length `n × active_cols` (`active_cols = sum(b1 - b0)`).
/// Never reads or multiplies any unselected columns!
pub fn apply_regions_q4_cols(
    regions: &[(&Q4Matrix, [usize; 2], [usize; 2])],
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
        ensure!(b0 < b1 && b1 <= total_cols && b0 >= prev_end, "apply_regions_q4_cols: bad col ranges");
        range_offsets.push(active_cols);
        active_cols += b1 - b0;
        prev_end = b1;
    }
    ensure!(s_compact.len() == n * active_cols, "apply_regions_q4_cols: compact share size mismatch");
    if active_cols == 0 || regions.is_empty() || rows == 0 || n == 0 {
        return Ok(vec![0u64; n * rows]);
    }

    let limbs = split_limbs_5x12(s_compact);
    use rayon::prelude::*;

    // Precompute active column slices per region: `Vec<(local_c0, local_c1, compact_src_off)>`
    let reg_col_slices: Vec<Vec<(usize, usize, usize)>> = regions
        .iter()
        .map(|&(_, _, [c0, c1])| {
            let mut v = Vec::new();
            for (ci, &[b0, b1]) in col_ranges.iter().enumerate() {
                let ov0 = b0.max(c0);
                let ov1 = b1.min(c1);
                if ov0 < ov1 {
                    v.push((ov0 - c0, ov1 - c0, range_offsets[ci] + (ov0 - b0)));
                }
            }
            v
        })
        .collect();

    // Fast path A: pure row-split shards spanning all columns (exact layout of `layers.*.down` on Qwen3-30B-A3B!).
    let mut sorted: Vec<(usize, &Q4Matrix, usize, usize)> = regions
        .iter()
        .enumerate()
        .filter(|(idx, _)| !reg_col_slices[*idx].is_empty())
        .map(|(idx, &(q, [r0, r1], _))| (idx, q, r0, r1))
        .collect();
    sorted.sort_by_key(|x| x.2);
    let disjoint_rows = sorted.windows(2).all(|w| w[0].3 <= w[1].2)
        && sorted.last().is_none_or(|x| x.3 <= rows);

    if disjoint_rows {
        if n == 1 {
            let a = [
                limbs[0].as_slice(),
                limbs[1].as_slice(),
                limbs[2].as_slice(),
                limbs[3].as_slice(),
                limbs[4].as_slice(),
            ];
            let mut out = vec![0u64; rows];
            let mut tasks: Vec<(&Q4Matrix, usize, &[(usize, usize, usize)], &mut [u64])> = Vec::new();
            let mut rest: &mut [u64] = &mut out[..];
            let mut cursor = 0usize;
            for (idx, q, r0, r1) in sorted {
                if r0 > cursor {
                    let (_, after) = rest.split_at_mut(r0 - cursor);
                    rest = after;
                }
                let (mut reg_slice, after) = rest.split_at_mut(r1 - r0);
                rest = after;
                cursor = r1;
                let mut local_r = 0usize;
                let cs = reg_col_slices[idx].as_slice();
                while !reg_slice.is_empty() {
                    let take = 64.min(reg_slice.len());
                    let (chunk, tail) = reg_slice.split_at_mut(take);
                    tasks.push((q, local_r, cs, chunk));
                    local_r += take;
                    reg_slice = tail;
                }
            }
            tasks.into_par_iter().for_each(|(q, local_r, cs, chunk)| {
                apply_q4_row_block_col_slices_n1(q, local_r, chunk, cs, a);
            });
            return Ok(out);
        }
        let a_toks: Vec<[&[i16]; 5]> = (0..n)
            .map(|t| {
                let off = t * active_cols;
                [
                    &limbs[0][off..off + active_cols],
                    &limbs[1][off..off + active_cols],
                    &limbs[2][off..off + active_cols],
                    &limbs[3][off..off + active_cols],
                    &limbs[4][off..off + active_cols],
                ]
            })
            .collect();
        let mut row_major = vec![0u64; rows * n];
        let mut tasks: Vec<(&Q4Matrix, usize, usize, &[(usize, usize, usize)], &mut [u64])> = Vec::new();
        let mut rest: &mut [u64] = &mut row_major[..];
        let mut cursor = 0usize;
        for (idx, q, r0, r1) in sorted {
            if r0 > cursor {
                let (_, after) = rest.split_at_mut((r0 - cursor) * n);
                rest = after;
            }
            let (mut reg_slice, after) = rest.split_at_mut((r1 - r0) * n);
            rest = after;
            cursor = r1;
            let mut local_r = 0usize;
            let cs = reg_col_slices[idx].as_slice();
            while !reg_slice.is_empty() {
                let take = 64.min(reg_slice.len() / n);
                let (chunk, tail) = reg_slice.split_at_mut(take * n);
                tasks.push((q, local_r, take, cs, chunk));
                local_r += take;
                reg_slice = tail;
            }
        }
        tasks.into_par_iter().for_each(|(q, local_r, nr, cs, chunk)| {
            apply_q4_row_block_col_slices_multi(q, local_r, nr, chunk, cs, &a_toks);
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

    // Fast path B / General (column-split shards where multiple regions contribute to the same rows).
    let a_toks: Vec<[&[i16]; 5]> = (0..n)
        .map(|t| {
            let off = t * active_cols;
            [
                &limbs[0][off..off + active_cols],
                &limbs[1][off..off + active_cols],
                &limbs[2][off..off + active_cols],
                &limbs[3][off..off + active_cols],
                &limbs[4][off..off + active_cols],
            ]
        })
        .collect();
    let mut row_major = vec![0u64; rows * n];
    row_major
        .par_chunks_mut(64 * n)
        .enumerate()
        .for_each(|(bi, chunk)| {
            let g_r0 = bi * 64;
            let g_nr = chunk.len() / n;
            let g_r1 = g_r0 + g_nr;
            for (idx, &(q, [r0, r1], _)) in regions.iter().enumerate() {
                let cs = &reg_col_slices[idx];
                if cs.is_empty() {
                    continue;
                }
                let ov0 = g_r0.max(r0);
                let ov1 = g_r1.min(r1);
                if ov0 >= ov1 {
                    continue;
                }
                let local_r0 = ov0 - r0;
                let nr = ov1 - ov0;
                let dst_off = (ov0 - g_r0) * n;
                if local_r0 % 4 == 0 {
                    apply_q4_row_block_col_slices_multi(q, local_r0, nr, &mut chunk[dst_off..dst_off + nr * n], cs, &a_toks);
                } else {
                    for j in 0..nr {
                        let mut one = vec![0u64; n];
                        for t in 0..n {
                            let mut s1 = [0u64; 1];
                            apply_q4_row_block_col_slices_n1(q, local_r0 + j, &mut s1, cs, a_toks[t]);
                            one[t] = s1[0];
                        }
                        for t in 0..n {
                            chunk[dst_off + j * n + t] = add(chunk[dst_off + j * n + t], one[t]);
                        }
                    }
                }
            }
        });
    let mut out = vec![0u64; n * rows];
    for r in 0..rows {
        let row = &row_major[r * n..(r + 1) * n];
        for t in 0..n {
            out[t * rows + r] = row[t];
        }
    }
    Ok(out)
}

/// Per-token sparse row-filtered `q4_g32` region evaluation (e.g., batched prefill or speculative
/// verification of MoE `gate_proj` + `up_proj` where each token `t` activates its own `top_k`
/// experts instead of the full batch union).
///
/// Groups `(token_idx, dst_off)` by unique row interval `[a0, a1)` so each active expert's
/// `Packed4x32` weights are read ONCE from RAM and evaluated ONLY on the subset of tokens that
/// actually routed to that expert (using 4-token / 2-token / 1-token AVX-512 VNNI kernels!).
pub fn apply_regions_q4_token_rows(
    regions: &[(&Q4Matrix, [usize; 2], [usize; 2])],
    total_rows: usize,
    cols: usize,
    token_ranges: &[Vec<[usize; 2]>],
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(token_ranges.len() == n, "apply_regions_q4_token_rows: token count mismatch");
    ensure!(s.len() == n * cols, "apply_regions_q4_token_rows: share size mismatch");
    if n == 0 || regions.is_empty() {
        return Ok(Vec::new());
    }
    let mut tok_offs: Vec<usize> = Vec::with_capacity(n + 1);
    tok_offs.push(0);
    for ranges in token_ranges {
        let mut tot = 0usize;
        let mut prev_end = 0usize;
        for &[a0, a1] in ranges {
            ensure!(a0 < a1 && a1 <= total_rows && a0 >= prev_end, "apply_regions_q4_token_rows: bad ranges");
            tot += a1 - a0;
            prev_end = a1;
        }
        tok_offs.push(tok_offs.last().unwrap() + tot);
    }
    let total_out = *tok_offs.last().unwrap();
    if total_out == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return apply_regions_q4_rows(regions, total_rows, cols, &token_ranges[0], s, 1);
    }

    let limbs = split_limbs_5x12(s);
    let a_toks: Vec<[&[i16]; 5]> = (0..n)
        .map(|t| {
            let off = t * cols;
            [
                &limbs[0][off..off + cols],
                &limbs[1][off..off + cols],
                &limbs[2][off..off + cols],
                &limbs[3][off..off + cols],
                &limbs[4][off..off + cols],
            ]
        })
        .collect();

    // Group `(tok_idx, dst_off)` by unique row interval `[a0, a1)` so shared experts read weights ONCE.
    let mut groups: std::collections::BTreeMap<[usize; 2], Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (t, ranges) in token_ranges.iter().enumerate() {
        let mut dst = 0usize;
        for &[a0, a1] in ranges {
            groups.entry([a0, a1]).or_default().push((t, dst));
            dst += a1 - a0;
        }
    }

    let all_full_cols = regions.iter().all(|(_, _, cw)| *cw == [0, cols]);
    use rayon::prelude::*;
    if all_full_cols {
        // Build flat parallel tasks: `(q, local_lo, len, dst_delta, group_idx)`
        let group_list: Vec<([usize; 2], Vec<(usize, usize)>)> = groups.into_iter().collect();
        let mut tasks: Vec<(&Q4Matrix, usize, usize, usize, usize)> = Vec::new();
        for (gi, &([a0, a1], _)) in group_list.iter().enumerate() {
            for &(q, [r0, r1], _) in regions {
                let ov0 = a0.max(r0);
                let ov1 = a1.min(r1);
                if ov0 >= ov1 {
                    continue;
                }
                let mut loc = ov0 - r0;
                let mut delta = ov0 - a0;
                let mut rem_len = ov1 - ov0;
                while rem_len > 0 {
                    let take = if rem_len <= 64 {
                        rem_len
                    } else {
                        let rem = (4 - (loc % 4)) % 4;
                        (64 - rem).max(4).min(rem_len)
                    };
                    tasks.push((q, loc, take, delta, gi));
                    loc += take;
                    delta += take;
                    rem_len -= take;
                }
            }
        }
        let partials: Vec<(usize, usize, usize, Vec<u64>)> = tasks
            .into_par_iter()
            .map(|(q, loc, len, delta, gi)| {
                let dests = &group_list[gi].1;
                let nt = dests.len();
                let mut sub_a: Vec<[&[i16]; 5]> = Vec::with_capacity(nt);
                for &(tok, _) in dests {
                    sub_a.push(a_toks[tok]);
                }
                let mut tmp = vec![0u64; len * nt];
                apply_q4_arbitrary_row_range_multi(q, loc, len, &mut tmp, &sub_a);
                (gi, delta, len, tmp)
            })
            .collect();
        let mut out = vec![0u64; total_out];
        for (gi, delta, len, tmp) in partials {
            let dests = &group_list[gi].1;
            let nt = dests.len();
            for j in 0..len {
                let row = &tmp[j * nt..(j + 1) * nt];
                for (si, &(tok, dst_base)) in dests.iter().enumerate() {
                    let o = &mut out[tok_offs[tok] + dst_base + delta + j];
                    *o = add(*o, row[si]);
                }
            }
        }
        return Ok(out);
    }

    // General fallback (2D tiled shards).
    let mut out = vec![0u64; total_out];
    for (t, ranges) in token_ranges.iter().enumerate() {
        let len = tok_offs[t + 1] - tok_offs[t];
        if len > 0 {
            let y = apply_regions_q4_rows(regions, total_rows, cols, ranges, &s[t * cols..(t + 1) * cols], 1)?;
            out[tok_offs[t]..tok_offs[t + 1]].copy_from_slice(&y);
        }
    }
    Ok(out)
}

/// Per-token sparse column-filtered `q4_g32` region evaluation (e.g., batched prefill or
/// speculative verification of MoE `down_proj` where each token `t` sends ONLY its own `top_k`
/// active experts' compact SwiGLU activations).
///
/// Groups `(token_idx, src_off)` by unique column interval `[b0, b1)` so each active expert's
/// `Packed4x32` column slice is loaded ONCE per 64-row block and multiplied ONLY against the
/// tokens that routed to that expert (using 4-token / 2-token / 1-token AVX-512 VNNI kernels!).
pub fn apply_regions_q4_token_cols(
    regions: &[(&Q4Matrix, [usize; 2], [usize; 2])],
    rows: usize,
    total_cols: usize,
    token_ranges: &[Vec<[usize; 2]>],
    s_compact: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(token_ranges.len() == n, "apply_regions_q4_token_cols: token count mismatch");
    if n == 0 || regions.is_empty() || rows == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    let mut tok_offs: Vec<usize> = Vec::with_capacity(n + 1);
    tok_offs.push(0);
    for ranges in token_ranges {
        let mut tot = 0usize;
        let mut prev_end = 0usize;
        for &[b0, b1] in ranges {
            ensure!(b0 < b1 && b1 <= total_cols && b0 >= prev_end, "apply_regions_q4_token_cols: bad ranges");
            tot += b1 - b0;
            prev_end = b1;
        }
        tok_offs.push(tok_offs.last().unwrap() + tot);
    }
    let total_in = *tok_offs.last().unwrap();
    ensure!(s_compact.len() == total_in, "apply_regions_q4_token_cols: compact share size mismatch");
    if total_in == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    if n == 1 {
        return apply_regions_q4_cols(regions, rows, total_cols, &token_ranges[0], s_compact, 1);
    }

    let limbs = split_limbs_5x12(s_compact);
    let a_toks: Vec<[&[i16]; 5]> = (0..n)
        .map(|t| {
            let lo = tok_offs[t];
            let hi = tok_offs[t + 1];
            [
                &limbs[0][lo..hi],
                &limbs[1][lo..hi],
                &limbs[2][lo..hi],
                &limbs[3][lo..hi],
                &limbs[4][lo..hi],
            ]
        })
        .collect();

    // Group `(tok_idx, src_off)` by unique column interval `[b0, b1)`.
    let mut col_groups: std::collections::BTreeMap<[usize; 2], Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (t, ranges) in token_ranges.iter().enumerate() {
        let mut src = 0usize;
        for &[b0, b1] in ranges {
            col_groups.entry([b0, b1]).or_default().push((t, src));
            src += b1 - b0;
        }
    }
    let col_group_list: Vec<([usize; 2], Vec<(usize, usize)>)> = col_groups.into_iter().collect();

    // Check fast path: Packed4x32 shards with 32-col aligned regions & intervals and 4-row aligned starts.
    // Supports BOTH row-split shards (`[0, total_cols]`) AND expert-aligned column-split shards
    // (`[0, rows] × [e0*ei, e1*ei]`), keeping full 4-token / 2-token AVX-512 VNNI speed!
    let all_g32_aligned = col_group_list.iter().all(|([b0, b1], _)| b0 % 32 == 0 && b1 % 32 == 0);
    let all_packed_aligned = regions.iter().all(|(q, [r0, _], [c0, c1])| {
        r0 % 4 == 0 && c0 % 32 == 0 && c1 % 32 == 0 && matches!(q.storage, Q4Storage::Packed4x32 { .. })
    });

    if all_g32_aligned && all_packed_aligned {
        use rayon::prelude::*;
        // Precompute overlapping col groups per region: `(col_group_idx, local_g0, ng, src_shift, len)`.
        let reg_overlaps: Vec<Vec<(usize, usize, usize, usize, usize)>> = regions
            .iter()
            .map(|&(_, _, [c0, c1])| {
                let mut v = Vec::new();
                for (gi, ([b0, b1], _)) in col_group_list.iter().enumerate() {
                    let ov0 = (*b0).max(c0);
                    let ov1 = (*b1).min(c1);
                    if ov0 < ov1 {
                        v.push((gi, (ov0 - c0) / 32, (ov1 - ov0) / 32, ov0 - b0, ov1 - ov0));
                    }
                }
                v
            })
            .collect();
        let mut row_major = vec![0u64; rows * n];
        row_major
            .par_chunks_mut(64 * n)
            .enumerate()
            .for_each(|(bi, chunk)| {
                let g_r0 = bi * 64;
                let g_nr = chunk.len() / n;
                let g_r1 = g_r0 + g_nr;
                // Collect regions overlapping this row block that also have active columns.
                let active_regs: Vec<(usize, &Q4Matrix, usize, usize, usize)> = regions
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &(q, [r0, r1], _))| {
                        if reg_overlaps[idx].is_empty() {
                            return None;
                        }
                        let ov0 = g_r0.max(r0);
                        let ov1 = g_r1.min(r1);
                        if ov0 >= ov1 {
                            return None;
                        }
                        Some((idx, q, ov0 - g_r0, ov0 - r0, ov1 - ov0))
                    })
                    .collect();
                if active_regs.is_empty() {
                    return;
                }
                // Common case: all active column-split regions span this entire 64-row block
                // (`dst_r0 == 0 && nr == g_nr`), so we fuse all column regions into ONE 5-limb
                // `band_acc` per 4-row band and reduce mod P only ONCE per band!
                let full_block = active_regs.iter().all(|&(_, q, dst_r0, local_r0, nr)| {
                    dst_r0 == 0 && nr == g_nr && local_r0 % 4 == 0 && local_r0 + nr <= (q.rows / 4) * 4
                });
                if full_block {
                    let mut ri = 0usize;
                    while ri + 4 <= g_nr {
                        let mut band_acc = vec![[[0i64; 5]; 4]; n];
                        for &(idx, q, _, local_r0, _) in &active_regs {
                            let Q4Storage::Packed4x32 {
                                band_scales,
                                band_panels,
                                ..
                            } = &q.storage
                            else {
                                unreachable!();
                            };
                            let rb = (local_r0 + ri) / 4;
                            let sc_base = rb * q.n_groups * 4;
                            let pan_base = rb * (q.cols / 32) * 64;
                            for &(gi, g0, ng, src_shift, len) in &reg_overlaps[idx] {
                                let toks = &col_group_list[gi].1;
                                let pan = &band_panels[pan_base + g0 * 64..];
                                let sc = &band_scales[sc_base + g0 * 4..];
                                let nt = toks.len();
                                let slice_of = |ti: usize| -> [&[i16]; 5] {
                                    let (tok, off) = toks[ti];
                                    let o = off + src_shift;
                                    [
                                        &a_toks[tok][0][o..o + len],
                                        &a_toks[tok][1][o..o + len],
                                        &a_toks[tok][2][o..o + len],
                                        &a_toks[tok][3][o..o + len],
                                        &a_toks[tok][4][o..o + len],
                                    ]
                                };
                                let mut k = 0usize;
                                while k + 4 <= nt {
                                    let part = eval_band_4r_4t_packed(
                                        pan,
                                        sc,
                                        ng,
                                        slice_of(k),
                                        slice_of(k + 1),
                                        slice_of(k + 2),
                                        slice_of(k + 3),
                                    );
                                    for dt in 0..4 {
                                        let tok = toks[k + dt].0;
                                        for rr in 0..4 {
                                            for j in 0..5 {
                                                band_acc[tok][rr][j] += part[rr][dt][j];
                                            }
                                        }
                                    }
                                    k += 4;
                                }
                                while k + 2 <= nt {
                                    let part = eval_band_4r_2t_packed(pan, sc, ng, slice_of(k), slice_of(k + 1));
                                    for dt in 0..2 {
                                        let tok = toks[k + dt].0;
                                        for rr in 0..4 {
                                            for j in 0..5 {
                                                band_acc[tok][rr][j] += part[rr][dt][j];
                                            }
                                        }
                                    }
                                    k += 2;
                                }
                                if k < nt {
                                    let part = eval_band_4r_1t_packed(pan, sc, ng, slice_of(k));
                                    let tok = toks[k].0;
                                    for rr in 0..4 {
                                        for j in 0..5 {
                                            band_acc[tok][rr][j] += part[rr][j];
                                        }
                                    }
                                }
                            }
                        }
                        for rr in 0..4 {
                            let base = (ri + rr) * n;
                            for tok in 0..n {
                                chunk[base + tok] =
                                    add(chunk[base + tok], combine_limbs_5x12(band_acc[tok][rr]));
                            }
                        }
                        ri += 4;
                    }
                    if ri < g_nr {
                        for &(idx, q, _, local_r0, _) in &active_regs {
                            let [c0, c1] = regions[idx].2;
                            for (tok, ranges) in token_ranges.iter().enumerate() {
                                let mut cs = Vec::new();
                                let mut off = 0usize;
                                for &[b0, b1] in ranges {
                                    let ov0 = b0.max(c0);
                                    let ov1 = b1.min(c1);
                                    if ov0 < ov1 {
                                        cs.push((ov0 - c0, ov1 - c0, off + (ov0 - b0)));
                                    }
                                    off += b1 - b0;
                                }
                                if !cs.is_empty() {
                                    let mut single = vec![0u64; g_nr - ri];
                                    apply_q4_row_block_col_slices_n1(q, local_r0 + ri, &mut single, &cs, a_toks[tok]);
                                    for j in 0..(g_nr - ri) {
                                        chunk[(ri + j) * n + tok] = add(chunk[(ri + j) * n + tok], single[j]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &(idx, q, dst_r0, local_r0, nr) in &active_regs {
                        let Q4Storage::Packed4x32 {
                            band_scales,
                            band_panels,
                            ..
                        } = &q.storage
                        else {
                            unreachable!();
                        };
                        let full_rows = (q.rows / 4) * 4;
                        let n_groups = q.n_groups;
                        let n_full_groups = q.cols / 32;
                        let mut ri = 0usize;
                        if local_r0 % 4 == 0 {
                            while ri + 4 <= nr && local_r0 + ri + 4 <= full_rows {
                                let rb = (local_r0 + ri) / 4;
                                let sc_base = rb * n_groups * 4;
                                let pan_base = rb * n_full_groups * 64;
                                let mut band_acc = vec![[[0i64; 5]; 4]; n];
                                for &(gi, g0, ng, src_shift, len) in &reg_overlaps[idx] {
                                    let toks = &col_group_list[gi].1;
                                    let pan = &band_panels[pan_base + g0 * 64..];
                                    let sc = &band_scales[sc_base + g0 * 4..];
                                    let nt = toks.len();
                                    let slice_of = |ti: usize| -> [&[i16]; 5] {
                                        let (tok, off) = toks[ti];
                                        let o = off + src_shift;
                                        [
                                            &a_toks[tok][0][o..o + len],
                                            &a_toks[tok][1][o..o + len],
                                            &a_toks[tok][2][o..o + len],
                                            &a_toks[tok][3][o..o + len],
                                            &a_toks[tok][4][o..o + len],
                                        ]
                                    };
                                    let mut k = 0usize;
                                    while k + 4 <= nt {
                                        let part = eval_band_4r_4t_packed(
                                            pan,
                                            sc,
                                            ng,
                                            slice_of(k),
                                            slice_of(k + 1),
                                            slice_of(k + 2),
                                            slice_of(k + 3),
                                        );
                                        for dt in 0..4 {
                                            let tok = toks[k + dt].0;
                                            for rr in 0..4 {
                                                for j in 0..5 {
                                                    band_acc[tok][rr][j] += part[rr][dt][j];
                                                }
                                            }
                                        }
                                        k += 4;
                                    }
                                    while k + 2 <= nt {
                                        let part = eval_band_4r_2t_packed(pan, sc, ng, slice_of(k), slice_of(k + 1));
                                        for dt in 0..2 {
                                            let tok = toks[k + dt].0;
                                            for rr in 0..4 {
                                                for j in 0..5 {
                                                    band_acc[tok][rr][j] += part[rr][dt][j];
                                                }
                                            }
                                        }
                                        k += 2;
                                    }
                                    if k < nt {
                                        let part = eval_band_4r_1t_packed(pan, sc, ng, slice_of(k));
                                        let tok = toks[k].0;
                                        for rr in 0..4 {
                                            for j in 0..5 {
                                                band_acc[tok][rr][j] += part[rr][j];
                                            }
                                        }
                                    }
                                }
                                for rr in 0..4 {
                                    let base = (dst_r0 + ri + rr) * n;
                                    for tok in 0..n {
                                        chunk[base + tok] =
                                            add(chunk[base + tok], combine_limbs_5x12(band_acc[tok][rr]));
                                    }
                                }
                                ri += 4;
                            }
                        }
                        if ri < nr {
                            let [c0, c1] = regions[idx].2;
                            for (tok, ranges) in token_ranges.iter().enumerate() {
                                let mut cs = Vec::new();
                                let mut off = 0usize;
                                for &[b0, b1] in ranges {
                                    let ov0 = b0.max(c0);
                                    let ov1 = b1.min(c1);
                                    if ov0 < ov1 {
                                        cs.push((ov0 - c0, ov1 - c0, off + (ov0 - b0)));
                                    }
                                    off += b1 - b0;
                                }
                                if !cs.is_empty() {
                                    let mut single = vec![0u64; nr - ri];
                                    apply_q4_row_block_col_slices_n1(q, local_r0 + ri, &mut single, &cs, a_toks[tok]);
                                    for j in 0..(nr - ri) {
                                        chunk[(dst_r0 + ri + j) * n + tok] =
                                            add(chunk[(dst_r0 + ri + j) * n + tok], single[j]);
                                    }
                                }
                            }
                        }
                    }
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

    // General exact fallback (RowMajor, non-32-aligned widths, or 2D column-split shards).
    let mut out = vec![0u64; n * rows];
    for (t, ranges) in token_ranges.iter().enumerate() {
        let lo = tok_offs[t];
        let hi = tok_offs[t + 1];
        if hi > lo {
            let y = apply_regions_q4_cols(
                regions,
                rows,
                total_cols,
                ranges,
                &s_compact[lo..hi],
                1,
            )?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&y);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use latent0_field::{P, lagrange_at_zero, make_shamir_shares, mul};

    fn ref_matvec(q: &Q4Matrix, s: &[u64], n: usize) -> Vec<u64> {
        let mut out = vec![0u64; n * q.rows];
        for t in 0..n {
            let x = &s[t * q.cols..(t + 1) * q.cols];
            for r in 0..q.rows {
                let mut acc = 0i128;
                for c in 0..q.cols {
                    acc += (q.get(r, c) as i128) * (to_signed(x[c]) as i128);
                }
                out[t * q.rows + r] = reduce_i128(acc);
            }
        }
        out
    }

    fn dot_fp(a: &[u64], b: &[u64]) -> u64 {
        a.iter().zip(b).fold(0u64, |acc, (&x, &y)| add(acc, mul(x, y)))
    }

    #[test]
    fn limb_5x12_roundtrip_exact_at_all_extremes() {
        let samples = [
            0u64,
            1,
            2,
            4095,
            4096,
            (1u64 << 24) - 1,
            1u64 << 24,
            (1u64 << 36) - 1,
            1u64 << 36,
            (1u64 << 48) - 1,
            1u64 << 48,
            P / 2,
            P / 2 + 1,
            P - 4096,
            P - 2,
            P - 1,
        ];
        let limbs = split_limbs_5x12(&samples);
        for (i, &s) in samples.iter().enumerate() {
            for j in 0..4 {
                assert!((0..=4095).contains(&limbs[j][i]), "limb {j} out of range");
            }
            assert!((-4096..=4095).contains(&limbs[4][i]), "limb 4 out of range");
            let rec = (limbs[0][i] as i128)
                + ((limbs[1][i] as i128) << 12)
                + ((limbs[2][i] as i128) << 24)
                + ((limbs[3][i] as i128) << 36)
                + ((limbs[4][i] as i128) << 48);
            assert_eq!(rec, to_signed(s) as i128, "limb roundtrip mismatch at s={s}");
            assert_eq!(reduce_i128(rec), s);
        }
    }

    #[test]
    fn q4_packed_and_row_major_match_exact_i128_across_shapes_and_odd_tails() {
        let shapes = [
            (1, 1),
            (3, 17),
            (4, 32),
            (7, 33),
            (11, 63),
            (16, 128),
            (19, 131),
            (65, 259),
            (131, 576),
        ];
        for (rows, cols) in shapes {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7919 + 13) % 509) as f32 - 254.0) / 137.0)
                .collect();
            let (raw, rf) = Q4Matrix::quantize_rows(&w, rows, cols).unwrap();
            let bytes = raw.region_bytes(&rf, [0, rows], [0, cols]).unwrap();
            let (mut pk, rf2) = Q4Matrix::from_region_bytes(rows, cols, &bytes).unwrap();
            assert_eq!(rf, rf2);
            pk.pack4x32();
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(raw.get(r, c), pk.get(r, c), "get mismatch ({rows}x{cols}) at ({r},{c})");
                }
            }
            for n in [1usize, 2, 3, 4, 5, 6, 8] {
                let s: Vec<u64> = (0..n * cols)
                    .map(|i| {
                        let base = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xA5A5_5A5A_F00D_CAFE;
                        base % P
                    })
                    .collect();
                let expected = ref_matvec(&raw, &s, n);
                assert_eq!(raw.apply(&s, n).unwrap(), expected, "RowMajor mismatch ({rows}x{cols}, n={n})");
                assert_eq!(pk.apply(&s, n).unwrap(), expected, "Packed4x32 mismatch ({rows}x{cols}, n={n})");
            }
            let r1: Vec<u64> = (0..rows).map(|i| (i as u64).wrapping_mul(0x517CC1B727220A95) % P).collect();
            let r2: Vec<u64> = (0..rows).map(|i| (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let vs_raw = raw.rt_mul_batch(&[&r1, &r2]);
            let vs_pk = pk.rt_mul_batch(&[&r1, &r2]);
            assert_eq!(vs_raw, vs_pk);
            let s1: Vec<u64> = (0..cols).map(|i| (i as u64 * 1000003 + 17) % P).collect();
            let y1 = pk.apply(&s1, 1).unwrap();
            assert_eq!(dot_fp(&r1, &y1), dot_fp(&vs_pk[0], &s1), "Freivalds failed for ({rows}x{cols})");
            assert_eq!(dot_fp(&r2, &y1), dot_fp(&vs_pk[1], &s1), "Freivalds failed for ({rows}x{cols})");
        }
    }

    #[test]
    fn q4_overflow_extremes_and_shamir_linearity_are_exact() {
        // Worst-case overflow stress: ALL weights = -32760 (m=4095, q=-8), ALL shares = P/2 + 1 (a4=-4096)
        // Tests the exact 8-group = 256-col (AVX-512) & 4-group = 128-col (AVX2) i32 boundary!
        let (rows, cols) = (8usize, 4096usize);
        let n_groups = cols / Q4_GROUP_SIZE;
        let scales = vec![Q4_MAX_SCALE; rows * n_groups];
        let mut packed = vec![0u8; rows * (cols / 2)];
        for r in 0..rows {
            for b in 0..(cols / 2) {
                let q0 = if r < 4 { Q4_MIN_Q } else { Q4_MAX_Q };
                let q1 = if r < 4 { Q4_MIN_Q } else { Q4_MAX_Q };
                packed[r * (cols / 2) + b] = encode_nibble_pair(q0, q1);
            }
        }
        let raw = Q4Matrix::from_row_major_parts(rows, cols, scales, packed).unwrap();
        let mut pk = Q4Matrix::from_row_major_parts(
            rows,
            cols,
            vec![Q4_MAX_SCALE; rows * n_groups],
            match &raw.storage {
                Q4Storage::RowMajor { packed, .. } => packed.clone(),
                _ => unreachable!(),
            },
        )
        .unwrap();
        assert!(pk.pack4x32());

        // Worst-case all-negative share `P / 2 + 1` -> `to_signed = -(2^60 - 1)` -> `a4 = -4096`
        for x in [
            vec![P / 2 + 1; cols],
            vec![P / 2; cols],
            (0..cols)
                .map(|c| match c % 4 {
                    0 => P - 1,
                    1 => P / 2,
                    2 => P / 2 + 1,
                    _ => 1,
                })
                .collect::<Vec<u64>>(),
        ] {
            let expected = ref_matvec(&raw, &x, 1);
            assert_eq!(pk.apply(&x, 1).unwrap(), expected, "overflow extreme mismatch");
        }

        let x: Vec<u64> = (0..cols).map(|c| (c as u64 + 13).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
        let expected = ref_matvec(&raw, &x, 1);
        let mut rng = rand::rng();
        let shares = make_shamir_shares(&mut rng, &x, 4, 2);
        let ys: Vec<Vec<u64>> = shares.iter().map(|si| pk.apply(si, 1).unwrap()).collect();
        let subset = [0usize, 2, 3];
        let lam = lagrange_at_zero(&subset);
        let mut recon = vec![0u64; rows];
        for (&idx, &l) in subset.iter().zip(&lam) {
            for r in 0..rows {
                recon[r] = add(recon[r], mul(l, ys[idx][r]));
            }
        }
        assert_eq!(recon, expected, "Shamir reconstruction over Q4Matrix failed");

        let rvec: Vec<u64> = (0..rows).map(|i| (i as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
        let v = pk.rt_mul_batch(&[&rvec]).pop().unwrap();
        assert_eq!(dot_fp(&rvec, &recon), dot_fp(&v, &x));
        let mut bad = pk;
        bad.corrupt_first_weight();
        let y_bad = bad.apply(&x, 1).unwrap();
        assert_ne!(dot_fp(&rvec, &y_bad), dot_fp(&v, &x), "Freivalds failed to catch Q4 weight corruption");
    }

    #[test]
    fn q4_apply_regions_row_and_col_split_exact() {
        let (rows, cols) = (85usize, 384usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 6151) % 389) as f32 - 194.0) / 113.0)
            .collect();
        let (raw, rf) = Q4Matrix::quantize_rows(&w, rows, cols).unwrap();
        let s1: Vec<u64> = (0..cols).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
        let s5: Vec<u64> = (0..5 * cols).map(|i| (i as u64).wrapping_mul(0x517CC1B727220A95) % P).collect();
        let ref1 = raw.apply(&s1, 1).unwrap();
        let ref5 = raw.apply(&s5, 5).unwrap();

        let mut sa = Q4Matrix::from_region_bytes(43, cols, &raw.region_bytes(&rf, [0, 43], [0, cols]).unwrap()).unwrap().0;
        let mut sb = Q4Matrix::from_region_bytes(42, cols, &raw.region_bytes(&rf, [43, 85], [0, cols]).unwrap()).unwrap().0;
        assert!(sa.pack4x32() && sb.pack4x32());
        assert_eq!(apply_regions_q4(&[(&sa, [0, 43], [0, cols]), (&sb, [43, 85], [0, cols])], rows, cols, &s1, 1).unwrap(), ref1);
        assert_eq!(apply_regions_q4(&[(&sa, [0, 43], [0, cols]), (&sb, [43, 85], [0, cols])], rows, cols, &s5, 5).unwrap(), ref5);

        let mut ca = Q4Matrix::from_region_bytes(rows, 128, &raw.region_bytes(&rf, [0, rows], [0, 128]).unwrap()).unwrap().0;
        let mut cb = Q4Matrix::from_region_bytes(rows, 256, &raw.region_bytes(&rf, [0, rows], [128, 384]).unwrap()).unwrap().0;
        assert!(ca.pack4x32() && cb.pack4x32());
        assert_eq!(apply_regions_q4(&[(&ca, [0, rows], [0, 128]), (&cb, [0, rows], [128, 384])], rows, cols, &s1, 1).unwrap(), ref1);
        assert_eq!(apply_regions_q4(&[(&ca, [0, rows], [0, 128]), (&cb, [0, rows], [128, 384])], rows, cols, &s5, 5).unwrap(), ref5);
    }

    #[test]
    fn q4_rejects_malformed_scales_and_truncated_payloads() {
        let mut bad = vec![0u8; q4_region_payload_bytes(4, 32)];
        bad[16..18].copy_from_slice(&(Q4_MAX_SCALE + 1).to_le_bytes());
        assert!(Q4Matrix::from_region_bytes(4, 32, &bad).is_err());
        assert!(Q4Matrix::from_region_bytes(4, 32, &bad[..bad.len() - 1]).is_err());
    }

    #[test]
    fn q4_sparse_rows_cols_and_per_expert_rt_mul_are_bit_exact() {
        // Simulates MoE `gu` (2*E*ei x hidden) and `down` (hidden x E*ei) with BOTH:
        // 1) 32-aligned expert width (`ei = 64`, unaligned shard split at row 145)
        // 2) odd non-32-aligned expert width (`ei = 13`, odd shard split at row 37)
        for (e, ei, hidden, gu_split, down_split) in [
            (8usize, 64usize, 128usize, 145usize, 53usize),
            (6usize, 13usize, 37usize, 41usize, 19usize),
        ] {
            let w_inter = e * ei;
            let gu_rows = 2 * w_inter;
            let w_gu: Vec<f32> = (0..gu_rows * hidden)
                .map(|i| (((i * 7919 + 31) % 509) as f32 - 254.0) / 119.0)
                .collect();
            let (raw_gu, rf_gu) = Q4Matrix::quantize_rows(&w_gu, gu_rows, hidden).unwrap();
            let mut s1 = Q4Matrix::from_region_bytes(
                gu_split,
                hidden,
                &raw_gu.region_bytes(&rf_gu, [0, gu_split], [0, hidden]).unwrap(),
            )
            .unwrap()
            .0;
            let mut s2 = Q4Matrix::from_region_bytes(
                gu_rows - gu_split,
                hidden,
                &raw_gu.region_bytes(&rf_gu, [gu_split, gu_rows], [0, hidden]).unwrap(),
            )
            .unwrap()
            .0;
            assert!(s1.pack4x32() && s2.pack4x32());

            let active = [1usize, 4usize];
            let row_ranges = [
                [active[0] * ei, (active[0] + 1) * ei],
                [active[1] * ei, (active[1] + 1) * ei],
                [w_inter + active[0] * ei, w_inter + (active[0] + 1) * ei],
                [w_inter + active[1] * ei, w_inter + (active[1] + 1) * ei],
            ];
            for n in [1usize, 2, 3, 4, 5, 6, 8] {
                let x: Vec<u64> = (0..n * hidden)
                    .map(|i| (i as u64 + 3).wrapping_mul(0x9E3779B97F4A7C15) % P)
                    .collect();
                let full_y = raw_gu.apply(&x, n).unwrap();
                let sparse_y = apply_regions_q4_rows(
                    &[(&s1, [0, gu_split], [0, hidden]), (&s2, [gu_split, gu_rows], [0, hidden])],
                    gu_rows,
                    hidden,
                    &row_ranges,
                    &x,
                    n,
                )
                .unwrap();
                let active_rows: usize = row_ranges.iter().map(|[a, b]| b - a).sum();
                let mut expected = Vec::with_capacity(n * active_rows);
                for t in 0..n {
                    for &[a, b] in &row_ranges {
                        expected.extend_from_slice(&full_y[t * gu_rows + a..t * gu_rows + b]);
                    }
                }
                assert_eq!(sparse_y, expected, "sparse rows mismatch (ei={ei}, n={n})");
            }

            // Per-expert Freivalds `rt_mul_batch_row_groups` must match `rt_mul_batch` on masked r
            let r1: Vec<u64> = (0..gu_rows).map(|i| (i as u64 + 1).wrapping_mul(0x517CC1B727220A95) % P).collect();
            let r2: Vec<u64> = (0..gu_rows).map(|i| (i as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let groups: Vec<Vec<[usize; 2]>> = (0..e)
                .map(|ex| vec![[ex * ei, (ex + 1) * ei], [w_inter + ex * ei, w_inter + (ex + 1) * ei]])
                .collect();
            let v_groups = raw_gu.rt_mul_batch_row_groups(&[&r1, &r2], &groups);
            let v_dense = raw_gu.rt_mul_batch(&[&r1, &r2]);
            // Sum of all expert v_e must equal dense v_dense bit-for-bit!
            for s in 0..2 {
                let mut sum = vec![0u64; hidden];
                for ex in 0..e {
                    for c in 0..hidden {
                        sum[c] = add(sum[c], v_groups[ex][s][c]);
                    }
                }
                assert_eq!(sum, v_dense[s], "sum of per-expert Freivalds v_e != v_dense");
            }
            // Verify sparse Gu output using ONLY active experts' v_e!
            let x1: Vec<u64> = (0..hidden).map(|i| (i as u64 * 1000003 + 19) % P).collect();
            let sparse_y1 = apply_regions_q4_rows(
                &[(&s1, [0, gu_split], [0, hidden]), (&s2, [gu_split, gu_rows], [0, hidden])],
                gu_rows,
                hidden,
                &row_ranges,
                &x1,
                1,
            )
            .unwrap();
            let mut r_act = Vec::new();
            for &[a, b] in &row_ranges {
                r_act.extend_from_slice(&r1[a..b]);
            }
            let mut v_act = vec![0u64; hidden];
            for &ex in &active {
                for c in 0..hidden {
                    v_act[c] = add(v_act[c], v_groups[ex][0][c]);
                }
            }
            assert_eq!(dot_fp(&r_act, &sparse_y1), dot_fp(&v_act, &x1), "sparse Gu Freivalds failed");

            // Now test sparse `down` (col-filtered across both row-split AND col-split shards!)
            let w_dn: Vec<f32> = (0..hidden * w_inter)
                .map(|i| (((i * 6151 + 17) % 389) as f32 - 194.0) / 113.0)
                .collect();
            let (raw_dn, rf_dn) = Q4Matrix::quantize_rows(&w_dn, hidden, w_inter).unwrap();
            let mut da = Q4Matrix::from_region_bytes(
                down_split,
                w_inter,
                &raw_dn.region_bytes(&rf_dn, [0, down_split], [0, w_inter]).unwrap(),
            )
            .unwrap()
            .0;
            let mut db = Q4Matrix::from_region_bytes(
                hidden - down_split,
                w_inter,
                &raw_dn.region_bytes(&rf_dn, [down_split, hidden], [0, w_inter]).unwrap(),
            )
            .unwrap()
            .0;
            assert!(da.pack4x32() && db.pack4x32());

            let col_ranges = [
                [active[0] * ei, (active[0] + 1) * ei],
                [active[1] * ei, (active[1] + 1) * ei],
            ];
            let active_cols = 2 * ei;
            for n in [1usize, 2, 3, 4, 5, 6, 8] {
                let m_compact: Vec<u64> = (0..n * active_cols)
                    .map(|i| (i as u64 + 11).wrapping_mul(0x9E3779B97F4A7C15) % P)
                    .collect();
                let mut m_full = vec![0u64; n * w_inter];
                for t in 0..n {
                    let mut off = 0usize;
                    for &[b0, b1] in &col_ranges {
                        let len = b1 - b0;
                        m_full[t * w_inter + b0..t * w_inter + b1]
                            .copy_from_slice(&m_compact[t * active_cols + off..t * active_cols + off + len]);
                        off += len;
                    }
                }
                let expected = raw_dn.apply(&m_full, n).unwrap();
                let sparse_dn = apply_regions_q4_cols(
                    &[(&da, [0, down_split], [0, w_inter]), (&db, [down_split, hidden], [0, w_inter])],
                    hidden,
                    w_inter,
                    &col_ranges,
                    &m_compact,
                    n,
                )
                .unwrap();
                assert_eq!(sparse_dn, expected, "sparse cols mismatch (ei={ei}, n={n})");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_q4_vs_i16_7b_shapes() {
        use std::time::Instant;
        for (name, rows, cols) in [
            ("7B-gate_up_half", 18944usize, 3584usize),
            ("7B-down", 3584usize, 18944usize),
            ("7B-qkv", 4608usize, 3584usize),
        ] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i.wrapping_mul(2654435761) >> 20) as i32 - 2048) as f32) / 1024.0)
                .collect();
            let mut q16 = crate::QMatrix::new_rows16(&w, rows, cols).unwrap();
            let mut q4 = crate::QMatrix::new_q4_g32(&w, rows, cols).unwrap();
            q16.pack4x8();
            q4.pack4x8();
            let s1: Vec<u64> = (0..cols).map(|i| (i as u64).wrapping_mul(0x9E3779B97F4A7C15) % P).collect();
            let s4: Vec<u64> = (0..4 * cols).map(|i| (i as u64).wrapping_mul(0x517CC1B727220A95) % P).collect();
            for (tag, s, n) in [("n=1", &s1, 1usize), ("n=4", &s4, 4usize)] {
                let _ = q16.apply(s, n).unwrap();
                let _ = q4.apply(s, n).unwrap();
                let iters = 5;
                let t16 = Instant::now();
                for _ in 0..iters {
                    let _ = std::hint::black_box(q16.apply(s, n).unwrap());
                }
                let ms16 = t16.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let t4 = Instant::now();
                for _ in 0..iters {
                    let _ = std::hint::black_box(q4.apply(s, n).unwrap());
                }
                let ms4 = t4.elapsed().as_secs_f64() * 1e3 / iters as f64;
                println!(
                    "{name:16} {rows}x{cols} {tag}: i16={ms16:7.2} ms | q4={ms4:7.2} ms | speedup={:.2}x | mem i16={:.1}MB q4={:.1}MB",
                    ms16 / ms4,
                    (rows * cols * 2) as f64 / 1e6,
                    q4_region_payload_bytes(rows, cols) as f64 / 1e6,
                );
            }
        }
    }

    #[test]
    fn q4_per_token_sparse_rows_and_cols_are_bit_exact() {
        // 8 experts, expert_inter = 64 (2 * Q4_GROUP_SIZE), hidden = 128 -> gu: 1024x128, down: 128x512
        let (experts, ei, hidden) = (8usize, 64usize, 128usize);
        let inter = experts * ei;
        let gu_rows = 2 * inter;
        let w_gu: Vec<f32> = (0..gu_rows * hidden)
            .map(|i| (((i * 2654435761 + 17) % 509) as f32 - 254.0) / 141.0)
            .collect();
        let (raw_gu, rf_gu) = Q4Matrix::quantize_rows(&w_gu, gu_rows, hidden).unwrap();
        // Split gu into 3 row-strip shards (mimicking 30B manifest layout!)
        let mut gu_shards = Vec::new();
        for [r0, r1] in [[0usize, 320], [320, 704], [704, gu_rows]] {
            let b = raw_gu.region_bytes(&rf_gu, [r0, r1], [0, hidden]).unwrap();
            let (mut m, _) = Q4Matrix::from_region_bytes(r1 - r0, hidden, &b).unwrap();
            assert!(m.pack4x32());
            gu_shards.push((m, [r0, r1], [0, hidden]));
        }
        let gu_refs: Vec<(&Q4Matrix, [usize; 2], [usize; 2])> =
            gu_shards.iter().map(|(m, r, c)| (m, *r, *c)).collect();

        let w_dn: Vec<f32> = (0..hidden * inter)
            .map(|i| (((i * 2246822519 + 31) % 509) as f32 - 254.0) / 139.0)
            .collect();
        let (raw_dn, rf_dn) = Q4Matrix::quantize_rows(&w_dn, hidden, inter).unwrap();
        let mut dn_shards = Vec::new();
        for [r0, r1] in [[0usize, 64], [64, hidden]] {
            let b = raw_dn.region_bytes(&rf_dn, [r0, r1], [0, inter]).unwrap();
            let (mut m, _) = Q4Matrix::from_region_bytes(r1 - r0, inter, &b).unwrap();
            assert!(m.pack4x32());
            dn_shards.push((m, [r0, r1], [0, inter]));
        }
        let dn_refs: Vec<(&Q4Matrix, [usize; 2], [usize; 2])> =
            dn_shards.iter().map(|(m, r, c)| (m, *r, *c)).collect();

        // 6 tokens with distinct, partially overlapping top-2 expert selections (hits 4t + 2t + 1t paths!)
        let tok_experts: Vec<Vec<usize>> = vec![
            vec![0, 3],
            vec![0, 5],
            vec![0, 3],
            vec![1, 5],
            vec![0, 7],
            vec![2, 3],
        ];
        let n = tok_experts.len();
        let gu_tok_ranges: Vec<Vec<[usize; 2]>> = tok_experts
            .iter()
            .map(|exps| {
                let mut v = Vec::new();
                for &e in exps {
                    v.push([e * ei, (e + 1) * ei]);
                }
                for &e in exps {
                    v.push([inter + e * ei, inter + (e + 1) * ei]);
                }
                v
            })
            .collect();
        let dn_tok_ranges: Vec<Vec<[usize; 2]>> = tok_experts
            .iter()
            .map(|exps| exps.iter().map(|&e| [e * ei, (e + 1) * ei]).collect())
            .collect();

        let s_gu: Vec<u64> = (0..n * hidden)
            .map(|i| ((i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x1234_5678_9ABC_DEF0) % P)
            .collect();
        let y_gu_tok = apply_regions_q4_token_rows(&gu_refs, gu_rows, hidden, &gu_tok_ranges, &s_gu, n).unwrap();
        let y_gu_full = ref_matvec(&raw_gu, &s_gu, n);
        let per_tok_gu = 4 * ei;
        assert_eq!(y_gu_tok.len(), n * per_tok_gu);
        for t in 0..n {
            let mut expected = Vec::with_capacity(per_tok_gu);
            for &[a0, a1] in &gu_tok_ranges[t] {
                expected.extend_from_slice(&y_gu_full[t * gu_rows + a0..t * gu_rows + a1]);
            }
            assert_eq!(&y_gu_tok[t * per_tok_gu..(t + 1) * per_tok_gu], expected.as_slice(), "gu token {t} mismatch");
        }

        // Now test per-token sparse down_proj against full matvec on zero-expanded compact vectors
        let per_tok_dn = 2 * ei;
        let s_dn_compact: Vec<u64> = (0..n * per_tok_dn)
            .map(|i| ((i as u64).wrapping_mul(0x517CC1B727220A95) ^ 0xCAFE_BABE_DEAD_BEEF) % P)
            .collect();
        let y_dn_tok = apply_regions_q4_token_cols(&dn_refs, hidden, inter, &dn_tok_ranges, &s_dn_compact, n).unwrap();
        let mut s_dn_expanded = vec![0u64; n * inter];
        for t in 0..n {
            let mut off = 0usize;
            for &[b0, b1] in &dn_tok_ranges[t] {
                let len = b1 - b0;
                s_dn_expanded[t * inter + b0..t * inter + b1]
                    .copy_from_slice(&s_dn_compact[t * per_tok_dn + off..t * per_tok_dn + off + len]);
                off += len;
            }
        }
        let y_dn_full = ref_matvec(&raw_dn, &s_dn_expanded, n);
        assert_eq!(y_dn_tok, y_dn_full, "down per-token sparse mismatch");
    }

    #[test]
    fn q4_packed4x32_mapped_roundtrip_is_bit_exact() {
        for &(rows, cols) in &[(16usize, 64usize), (27, 99), (64, 128), (19, 37)] {
            let weights: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 37 + 13) % 200) as f32 - 100.0) * 0.005)
                .collect();
            let (raw, rf) = Q4Matrix::quantize_rows(&weights, rows, cols).unwrap();
            let (mut packed, _) = Q4Matrix::quantize_rows(&weights, rows, cols).unwrap();
            packed.pack4x32();

            // Simulate a 128-byte `.p4x32` file header followed by two regions back-to-back.
            let mut file_bytes = vec![0u8; 128];
            packed.write_packed4x32_region(&rf, &mut file_bytes).unwrap();
            let reg2_off = file_bytes.len();
            assert_eq!(reg2_off % 64, 0, "region 2 must start 64-byte aligned");
            packed.write_packed4x32_region(&rf, &mut file_bytes).unwrap();

            let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(file_bytes);
            let (m1, rf1, next1) =
                unsafe { Q4Matrix::from_packed4x32_mapped(owner.clone(), 128, rows, cols) }.unwrap();
            assert_eq!(next1, reg2_off);
            assert_eq!(rf1, rf);
            let (m2, rf2, next2) =
                unsafe { Q4Matrix::from_packed4x32_mapped(owner.clone(), next1, rows, cols) }.unwrap();
            assert_eq!(next2, (*owner).as_ref().len());
            assert_eq!(rf2, rf);

            let n = 4usize;
            let s: Vec<u64> = (0..n * cols)
                .map(|i| ((i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xA5A5_5A5A_1234_5678) % P)
                .collect();
            let y_ref = ref_matvec(&raw, &s, n);
            assert_eq!(m1.apply(&s, n).unwrap(), y_ref, "mapped region 1 dense mismatch ({rows}x{cols})");
            assert_eq!(m2.apply(&s, n).unwrap(), y_ref, "mapped region 2 dense mismatch ({rows}x{cols})");

        let r_ch: Vec<u64> = (0..rows)
            .map(|i| ((i as u64).wrapping_mul(0x517CC1B727220A95) + 7) % P)
            .collect();
        assert_eq!(
            m1.rt_mul_batch(&[r_ch.as_slice()]),
            packed.rt_mul_batch(&[r_ch.as_slice()]),
            "mapped rt_mul_batch mismatch ({rows}x{cols})"
        );
        }
    }

    #[test]
    fn q4_matvec_f32_batch_matches_exact_dequant_across_layouts() {
        for &(rows, cols) in &[(16usize, 64usize), (27, 99), (64, 128), (19, 37), (320, 256)] {
            let weights: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 37 + 13) % 200) as f32 - 100.0) * 0.005)
                .collect();
            let (raw, rf) = Q4Matrix::quantize_rows(&weights, rows, cols).unwrap();
            let (mut packed, _) = Q4Matrix::quantize_rows(&weights, rows, cols).unwrap();
            packed.pack4x32();

            let xs_owned: Vec<Vec<f32>> = (0..4)
                .map(|t| {
                    (0..cols)
                        .map(|c| ((((t * 131 + c * 17 + 5) % 199) as f32) - 99.0) * 0.02)
                        .collect()
                })
                .collect();
            let xs: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();

            let out_raw = raw.matvec_f32_batch(&rf, &xs).unwrap();
            let out_packed = packed.matvec_f32_batch(&rf, &xs).unwrap();
            assert_eq!(out_raw.len(), xs.len());
            assert_eq!(out_packed.len(), xs.len());

            for (t, x) in xs.iter().enumerate() {
                for r in 0..rows {
                    let mut ref_acc = 0.0f64;
                    for c in 0..cols {
                        let g = c / Q4_GROUP_SIZE;
                        let w_int = (raw.group_scale(r, g) as f64) * (raw.get_q(r, c) as f64);
                        ref_acc += w_int * (x[c] as f64);
                    }
                    let expected = (ref_acc * 2.0f64.powi(-rf[r])) as f32;
                    let e_raw = (out_raw[t][r] - expected).abs();
                    let e_packed = (out_packed[t][r] - expected).abs();
                    let tol = expected.abs() * 1e-4 + 1e-5;
                    assert!(
                        e_raw <= tol,
                        "row-major matvec_f32 mismatch ({rows}x{cols} t={t} r={r}): got {} want {}",
                        out_raw[t][r],
                        expected
                    );
                    assert!(
                        e_packed <= tol,
                        "packed matvec_f32 mismatch ({rows}x{cols} t={t} r={r}): got {} want {}",
                        out_packed[t][r],
                        expected
                    );
                }
            }
        }
    }
}
