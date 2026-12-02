//! Larger-Than-Memory In-Binary Chunk-Streaming Execution Engine (`.latent` v3).
//!
//! Executes a compiled model directly from a `.latent` v3 file OR from the running standalone
//! executable binary itself (`L0BUNDL3`) under STRICT memory budgets — even when the model is
//! vastly larger than available RAM!
//!
//! Supports 5 real strategies (all executing ZERO-COPY directly over raw `&[u8]` chunk slices!):
//! 1. `StreamMode::Resident`   — All layers resident in RAM (baseline speed & peak RSS).
//! 2. `StreamMode::MmapEvict`  — Zero-copy `mmap(MAP_PRIVATE)` on the binary itself +
//!                               `madvise(MADV_WILLNEED)` lookahead on layer `l+1` +
//!                               `madvise(MADV_DONTNEED)` immediate physical page eviction after layer `l`!
//! 3. `StreamMode::PreadRing`  — **Double-Buffered 2-Layer Fixed-Arena Ping-Pong**:
//!                               allocates ONLY 2 reusable layer buffers (`2 * single_layer_bytes`).
//!                               A dedicated I/O thread `pread()`s layer `l+1` while 4 compute threads
//!                               execute layer `l`, plus `posix_fadvise(POSIX_FADV_DONTNEED)`!
//! 4. `StreamMode::ZstdRing`   — Same double-buffered ping-pong ring, reading `zstd`-compressed layer
//!                               chunks from the binary and decompressing layer `l+1` in parallel!
//! 5. `StreamMode::Hybrid(mib)`— Pins layers `0..K` in RAM up to `mib` budget; streams `K..L` via `PreadRing`!

use crate::bp_group_exec::{GroupPreparedAct, axpy_f32_avx2, dot_f32_avx2};
use crate::fast_kernels::PreparedAct;
use crate::fast_llm::{fwht_block_inplace, largest_pow2_divisor, precompute_rope};
use crate::llm::{KvCache, process_rss_bytes};
use crate::spin_llm::argmax_f32;
use crate::spin_pool::FastSpinPool;
use anyhow::{Result, bail};
use half::f16;
use model_compiler::gptq::BitplaneGrid;
use model_compiler::latent_v3::{ChunkRef, LatentV3Handle};
use model_compiler::weights::Q4_BLOCK;
use serde::{Deserialize, Serialize};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamMode {
    Resident,
    MmapEvict,
    PreadRing,
    ZstdRing,
    Hybrid { ram_budget_mib: usize },
}

/// Zero-copy borrowed view of a serialized linear operator inside a chunk buffer `&'a [u8]`!
enum BorrowedOp<'a> {
    Q4Repack {
        rows: usize,
        cols: usize,
        n_blocks: usize,
        n_row4: usize,
        data: &'a [u8],
    },
    GroupBp {
        rows: usize,
        cols: usize,
        bits: usize,
        group_size: usize,
        grid: BitplaneGrid,
        n_groups: usize,
        n_sub32: usize,
        n_row_tiles: usize,
        scales_bytes: &'a [u8],
        planes: Vec<&'a [u8]>,
    },
}

struct BorrowedLayer<'a> {
    input_norm: &'a [f32],
    post_norm: &'a [f32],
    q_bias: Option<&'a [f32]>,
    k_bias: Option<&'a [f32]>,
    v_bias: Option<&'a [f32]>,
    down_signs: Option<&'a [f32]>,
    q_proj: BorrowedOp<'a>,
    k_proj: BorrowedOp<'a>,
    v_proj: BorrowedOp<'a>,
    o_proj: BorrowedOp<'a>,
    gate_proj: BorrowedOp<'a>,
    up_proj: BorrowedOp<'a>,
    down_proj: BorrowedOp<'a>,
}

fn parse_f32_slice<'a>(buf: &'a [u8], pos: &mut usize) -> &'a [f32] {
    let n = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let blen = n * 4;
    let raw = &buf[*pos..*pos + blen];
    *pos += blen;
    unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n) }
}

fn parse_opt_f32_slice<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [f32]> {
    let s = parse_f32_slice(buf, pos);
    if s.is_empty() { None } else { Some(s) }
}

fn parse_borrowed_op<'a>(buf: &'a [u8], pos: &mut usize) -> BorrowedOp<'a> {
    let rows = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(buf[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
    let kind = u32::from_le_bytes(buf[*pos + 8..*pos + 12].try_into().unwrap());
    let meta = u32::from_le_bytes(buf[*pos + 12..*pos + 16].try_into().unwrap());
    *pos += 16;
    if kind == 1 {
        let nb = cols.div_ceil(Q4_BLOCK);
        let n_row4 = rows.div_ceil(4);
        let blen = n_row4 * nb * 72;
        let data = &buf[*pos..*pos + blen];
        *pos += blen;
        BorrowedOp::Q4Repack { rows, cols, n_blocks: nb, n_row4, data }
    } else {
        let bits = (meta & 0xFF) as usize;
        let group_size = ((meta >> 8) & 0xFFFF) as usize;
        let grid = if (meta >> 24) == 1 { BitplaneGrid::BalancedOdd } else { BitplaneGrid::TwosComplement };
        let n_groups = cols.div_ceil(group_size);
        let n_sub32 = cols.div_ceil(32);
        let n_row_tiles = rows.div_ceil(32);
        let sc_bytes = n_row_tiles * n_groups * 32 * 2;
        let scales_bytes = &buf[*pos..*pos + sc_bytes];
        *pos += sc_bytes;
        let plen = n_row_tiles * n_sub32 * 4 * 32;
        let mut planes = Vec::with_capacity(bits);
        for _ in 0..bits {
            planes.push(&buf[*pos..*pos + plen]);
            *pos += plen;
        }
        BorrowedOp::GroupBp { rows, cols, bits, group_size, grid, n_groups, n_sub32, n_row_tiles, scales_bytes, planes }
    }
}

fn parse_borrowed_layer<'a>(buf: &'a [u8]) -> BorrowedLayer<'a> {
    let mut pos = 0usize;
    let input_norm = parse_f32_slice(buf, &mut pos);
    let post_norm = parse_f32_slice(buf, &mut pos);
    let q_bias = parse_opt_f32_slice(buf, &mut pos);
    let k_bias = parse_opt_f32_slice(buf, &mut pos);
    let v_bias = parse_opt_f32_slice(buf, &mut pos);
    let down_signs = parse_opt_f32_slice(buf, &mut pos);
    let q_proj = parse_borrowed_op(buf, &mut pos);
    let k_proj = parse_borrowed_op(buf, &mut pos);
    let v_proj = parse_borrowed_op(buf, &mut pos);
    let o_proj = parse_borrowed_op(buf, &mut pos);
    let gate_proj = parse_borrowed_op(buf, &mut pos);
    let up_proj = parse_borrowed_op(buf, &mut pos);
    let down_proj = parse_borrowed_op(buf, &mut pos);
    BorrowedLayer {
        input_norm, post_norm, q_bias, k_bias, v_bias, down_signs,
        q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
    }
}

/// Zero-copy AVX2 execution of `BorrowedOp` over `FastSpinPool`!
#[cfg(target_arch = "x86_64")]
fn exec_borrowed_op(
    op: &BorrowedOp<'_>,
    q8: &PreparedAct,
    gbp: &GroupPreparedAct,
    y: &mut [f32],
    pool: &FastSpinPool,
) {
    match op {
        BorrowedOp::Q4Repack { rows, cols, n_blocks, n_row4, data } => {
            let rows = *rows;
            let nb = *n_blocks;
            let nr4 = *n_row4;
            let d_ptr = data.as_ptr() as usize;
            let y_ptr = y.as_mut_ptr() as usize;
            let run_slice = |r4_start: usize, r4_end: usize| unsafe {
                let mask_lo = _mm_set1_epi8(0x0F);
                let ones_16 = _mm256_set1_epi16(1);
                let dp = d_ptr as *const u8;
                let yp = y_ptr as *mut f32;
                let xq_ptr = q8.q8_qs.as_ptr();
                let xs_ptr = q8.q8_scales.as_ptr();
                let xsum_ptr = q8.q8_blk_sums.as_ptr();
                for r4 in r4_start..r4_end {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    let mut bias4 = _mm_setzero_ps();
                    let row_base = r4 * nb * 72;
                    for b in 0..nb {
                        let bptr = dp.add(row_base + b * 72);
                        if b + 4 < nb {
                            _mm_prefetch(dp.add(row_base + (b + 4) * 72) as *const i8, _MM_HINT_T0);
                        }
                        let vx = _mm256_loadu_si256(xq_ptr.add(b * Q4_BLOCK) as *const __m256i);
                        let dx = *xs_ptr.add(b);
                        let sc4 = _mm_cvtph_ps(_mm_loadl_epi64(bptr as *const __m128i));
                        bias4 = _mm_fmadd_ps(sc4, _mm_set1_ps((*xsum_ptr.add(b) as f32) * (-8.0 * dx)), bias4);
                        let mut d_arr = [0.0f32; 4];
                        _mm_storeu_ps(d_arr.as_mut_ptr(), _mm_mul_ps(sc4, _mm_set1_ps(dx)));
                        macro_rules! dr {
                            ($k:expr, $acc:expr) => {{
                                let q128 = _mm_loadu_si128(bptr.add(8 + $k * 16) as *const __m128i);
                                let lo = _mm_and_si128(q128, mask_lo);
                                let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), mask_lo);
                                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set_m128i(hi, lo), vx), ones_16);
                                $acc = _mm256_fmadd_ps(_mm256_set1_ps(d_arr[$k]), _mm256_cvtepi32_ps(p32), $acc);
                            }};
                        }
                        dr!(0, acc0);
                        dr!(1, acc1);
                        dr!(2, acc2);
                        dr!(3, acc3);
                    }
                    let s01 = _mm256_hadd_ps(acc0, acc1);
                    let s23 = _mm256_hadd_ps(acc2, acc3);
                    let s0123 = _mm256_hadd_ps(s01, s23);
                    let sum4 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1)), bias4);
                    let mut out4 = [0.0f32; 4];
                    _mm_storeu_ps(out4.as_mut_ptr(), sum4);
                    let r0 = r4 * 4;
                    let rem = (rows - r0).min(4);
                    for k in 0..rem { *yp.add(r0 + k) = out4[k]; }
                }
            };
            if pool.num_threads() <= 1 || rows * (*cols) < 131_072 {
                run_slice(0, nr4);
            } else {
                pool.run(|tid, nt| {
                    let r0 = (nr4 * tid) / nt;
                    let r1 = (nr4 * (tid + 1)) / nt;
                    if r0 < r1 { run_slice(r0, r1); }
                });
            }
        }
        BorrowedOp::GroupBp { rows, cols, bits, group_size, grid, n_groups, n_sub32, n_row_tiles, scales_bytes, planes } => {
            let rows = *rows;
            let bits = *bits;
            let ng = *n_groups;
            let ns = *n_sub32;
            let nrt = *n_row_tiles;
            let sub_per_g = *group_size / 32;
            let balanced = *grid == BitplaneGrid::BalancedOdd;
            let odd_bias: i32 = (1i32 << bits) - 1;
            let sc_base_ptr = scales_bytes.as_ptr() as usize;
            let p0 = planes[0].as_ptr() as usize;
            let p1 = planes[1].as_ptr() as usize;
            let p2 = if bits >= 3 { planes[2].as_ptr() as usize } else { p0 };
            let p3 = if bits >= 4 { planes[3].as_ptr() as usize } else { p0 };
            let y_ptr = y.as_mut_ptr() as usize;

            let run_tiles = |rt0: usize, rt1: usize| unsafe {
                let mask_lo = _mm256_set1_epi8(0x0F);
                let p0_ptr = p0 as *const u8;
                let p1_ptr = p1 as *const u8;
                let p2_ptr = p2 as *const u8;
                let p3_ptr = p3 as *const u8;
                let sc_raw = sc_base_ptr as *const u8;
                let yp = y_ptr as *mut f32;

                for rt in rt0..rt1 {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    for g in 0..ng {
                        let mut m0_a = _mm256_setzero_si256();
                        let mut m0_b = _mm256_setzero_si256();
                        let mut m1_a = _mm256_setzero_si256();
                        let mut m1_b = _mm256_setzero_si256();
                        let mut m2_a = _mm256_setzero_si256();
                        let mut m2_b = _mm256_setzero_si256();
                        let mut m3_a = _mm256_setzero_si256();
                        let mut m3_b = _mm256_setzero_si256();
                        let sb0 = g * sub_per_g;
                        let sb1 = (sb0 + sub_per_g).min(ns);
                        for sb in sb0..sb1 {
                            let toff = (rt * ns + sb) * 4 * 32;
                            for gp in 0..4 {
                                let o0 = (sb * 8 + 2 * gp) * 16;
                                let o1 = (sb * 8 + 2 * gp + 1) * 16;
                                let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(gbp.i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                                let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(gbp.i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                                let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(gbp.i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                                let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(gbp.i16_lut_hi.as_ptr().add(o1) as *const __m128i));
                                let goff = toff + gp * 32;
                                macro_rules! ap {
                                    ($ptr:expr, $pa:expr, $pb:expr) => {{
                                        let raw = _mm256_loadu_si256($ptr.add(goff) as *const __m256i);
                                        let n0 = _mm256_and_si256(raw, mask_lo);
                                        let n1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                                        let l0 = _mm256_shuffle_epi8(lo0, n0);
                                        let h0 = _mm256_shuffle_epi8(hi0, n0);
                                        let l1 = _mm256_shuffle_epi8(lo1, n1);
                                        let h1 = _mm256_shuffle_epi8(hi1, n1);
                                        $pa = _mm256_add_epi16($pa, _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)));
                                        $pb = _mm256_add_epi16($pb, _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)));
                                    }};
                                }
                                ap!(p0_ptr, m0_a, m0_b);
                                ap!(p1_ptr, m1_a, m1_b);
                                if bits >= 3 { ap!(p2_ptr, m2_a, m2_b); }
                                if bits >= 4 { ap!(p3_ptr, m3_a, m3_b); }
                            }
                        }
                        let bias_v = _mm256_set1_epi32(odd_bias * (*gbp.g_sums.get_unchecked(g)));
                        let unpack = |pa: __m256i, pb: __m256i| -> [__m256i; 4] {
                            [
                                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(pa)),
                                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(pb)),
                                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(pa, 1)),
                                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(pb, 1)),
                            ]
                        };
                        let r0 = unpack(m0_a, m0_b);
                        let r1 = unpack(m1_a, m1_b);
                        let r2 = if bits >= 3 { unpack(m2_a, m2_b) } else { [_mm256_setzero_si256(); 4] };
                        let r3 = if bits >= 4 { unpack(m3_a, m3_b) } else { [_mm256_setzero_si256(); 4] };
                        let sc_ptr = sc_raw.add((rt * ng + g) * 64) as *const __m128i;
                        let dxv = _mm256_set1_ps(*gbp.g_scales.get_unchecked(g));
                        let accs = [&mut acc0, &mut acc1, &mut acc2, &mut acc3];
                        for q in 0..4 {
                            let w = match (balanced, bits) {
                                (true, 4) => {
                                    let u = _mm256_add_epi32(
                                        _mm256_add_epi32(_mm256_slli_epi32(r0[q], 3), _mm256_slli_epi32(r1[q], 2)),
                                        _mm256_add_epi32(_mm256_slli_epi32(r2[q], 1), r3[q]),
                                    );
                                    _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                                }
                                (true, 3) => {
                                    let u = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(r0[q], 2), _mm256_slli_epi32(r1[q], 1)), r2[q]);
                                    _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                                }
                                (true, _) => {
                                    let u = _mm256_add_epi32(_mm256_slli_epi32(r0[q], 1), r1[q]);
                                    _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                                }
                                (false, 4) => _mm256_add_epi32(
                                    _mm256_sub_epi32(_mm256_slli_epi32(r1[q], 2), _mm256_slli_epi32(r0[q], 3)),
                                    _mm256_add_epi32(_mm256_slli_epi32(r2[q], 1), r3[q]),
                                ),
                                (false, 3) => _mm256_add_epi32(_mm256_sub_epi32(_mm256_slli_epi32(r1[q], 1), _mm256_slli_epi32(r0[q], 2)), r2[q]),
                                (false, _) => _mm256_sub_epi32(r1[q], _mm256_slli_epi32(r0[q], 1)),
                            };
                            let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(q))), dxv);
                            *accs[q] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(w), *accs[q]);
                        }
                    }
                    let mut out = [0.0f32; 32];
                    _mm256_storeu_ps(out.as_mut_ptr(), acc0);
                    _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
                    _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
                    _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
                    let r0 = rt * 32;
                    let rem = (rows - r0).min(32);
                    for k in 0..rem { *yp.add(r0 + k) = out[k]; }
                }
            };
            if pool.num_threads() <= 1 || rows * (*cols) < 131_072 {
                run_tiles(0, nrt);
            } else {
                pool.run(|tid, nt| {
                    let rt0 = (nrt * tid) / nt;
                    let rt1 = (nrt * (tid + 1)) / nt;
                    if rt0 < rt1 { run_tiles(rt0, rt1); }
                });
            }
        }
    }
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
}

#[inline]
fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * cos_row[i] - x1 * sin_row[i];
            v[base + i + half] = x0 * sin_row[i] + x1 * cos_row[i];
        }
    }
}

fn read_chunk_into(
    file: &std::fs::File,
    payload_base: u64,
    cref: &ChunkRef,
    raw_dst: &mut Vec<u8>,
    comp_tmp: &mut Vec<u8>,
    drop_page_cache: bool,
) -> Result<()> {
    let abs_off = payload_base + cref.offset;
    if cref.compressed {
        comp_tmp.resize(cref.stored_len as usize, 0);
        file.read_exact_at(comp_tmp, abs_off)?;
        raw_dst.resize(cref.raw_len as usize, 0);
        let n = zstd::bulk::decompress_to_buffer(comp_tmp, raw_dst)?;
        raw_dst.truncate(n);
    } else {
        raw_dst.resize(cref.raw_len as usize, 0);
        file.read_exact_at(raw_dst, abs_off)?;
    }
    if drop_page_cache {
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                abs_off as libc::off_t,
                cref.stored_len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    Ok(())
}

/// Look up ONE token embedding row directly from disk via `pread()` (~1-2 KiB, NEVER loads full table into RAM!).
fn read_single_embed_row(handle: &LatentV3Handle, token_id: u32, x_out: &mut [f32]) -> Result<()> {
    let tid = (token_id as usize).min(handle.manifest.arch.vocab_size - 1);
    let rb = handle.manifest.embed_row_bytes;
    let abs_off = handle.payload_base_offset + handle.manifest.embed_chunk.offset + (tid * rb) as u64;
    let mut row_raw = vec![0u8; rb];
    handle.file.read_exact_at(&mut row_raw, abs_off)?;
    let nb = rb / 18;
    for b in 0..nb {
        let off = b * 18;
        let d = f16::from_le_bytes([row_raw[off], row_raw[off + 1]]).to_f32();
        for j in 0..16 {
            let byte = row_raw[off + 2 + j];
            let lo = ((byte & 0x0F) as i32 - 8) as f32 * d;
            let hi = ((byte >> 4) as i32 - 8) as f32 * d;
            let c0 = b * 32 + j;
            if c0 < x_out.len() { x_out[c0] = lo; }
            if c0 + 16 < x_out.len() { x_out[c0 + 16] = hi; }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamBenchResult {
    pub model: String,
    pub mode: String,
    pub weight_mode: String,
    pub file_mib: f64,
    pub max_layer_mib: f64,
    pub pinned_layers: usize,
    pub total_layers: usize,
    pub startup_ms: f64,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub peak_rss_mib: f64,
    pub current_rss_mib: f64,
    pub bytes_streamed_per_token_mib: f64,
    pub effective_stream_gbs: f64,
    pub generated_text: String,
}

/// Run end-to-end streaming inference from a `.latent` v3 package or standalone `L0BUNDL3` executable!
pub fn run_streaming_v3(
    path: &Path,
    mode: StreamMode,
    prompt: &str,
    max_tokens: usize,
    threads: usize,
    drop_page_cache: bool,
) -> Result<StreamBenchResult> {
    let t_start = Instant::now();
    let handle = Arc::new(LatentV3Handle::open_embedded_or_file(path)?);
    let arch = &handle.manifest.arch;
    let tok = Tokenizer::from_bytes(&handle.tokenizer_json).map_err(|e| anyhow::anyhow!("{e}"))?;
    let nl = arch.num_hidden_layers;
    let h_dim = arch.hidden_size;
    let inter = arch.intermediate_size;
    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_key_value_heads;
    let head_dim = h_dim / n_heads;
    let kv_dim = n_kv * head_dim;
    let gqa = n_heads / n_kv;
    let eps = arch.rms_norm_eps as f32;
    let half = head_dim / 2;
    let gs = handle.manifest.group_size;
    let (rope_cos, rope_sin) = precompute_rope(arch, 1024);
    let pool = FastSpinPool::new(threads);

    // Prepare storage backing depending on StreamMode!
    let mut resident_layers: Vec<Vec<u8>> = Vec::new();
    let mut resident_lm_head: Option<Vec<u8>> = None;
    let mut mmap_ptr: *mut libc::c_void = std::ptr::null_mut();
    let mut mmap_len: usize = 0;
    let mut pinned_layers = 0usize;

    let mut comp_tmp = Vec::new();
    match mode {
        StreamMode::Resident => {
            resident_layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let mut buf = Vec::new();
                read_chunk_into(&handle.file, handle.payload_base_offset, &handle.manifest.layer_chunks[l], &mut buf, &mut comp_tmp, false)?;
                resident_layers.push(buf);
            }
            let mut lmb = Vec::new();
            read_chunk_into(&handle.file, handle.payload_base_offset, &handle.manifest.lm_head_chunk, &mut lmb, &mut comp_tmp, false)?;
            resident_lm_head = Some(lmb);
            pinned_layers = nl;
        }
        StreamMode::MmapEvict => {
            if handle.manifest.layer_chunks.iter().any(|c| c.compressed) {
                bail!("MmapEvict requires uncompressed .latent v3 package (use PreadRing or ZstdRing for compressed packages)");
            }
            mmap_len = handle.file_bytes as usize;
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    mmap_len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    handle.file.as_raw_fd(),
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                bail!("mmap failed for {}", path.display());
            }
            mmap_ptr = p;
        }
        StreamMode::PreadRing | StreamMode::ZstdRing => {
            // Zero layers pinned! Maximum RAM = 2 layer ping-pong buffers + lm_head stream buffer!
            pinned_layers = 0;
        }
        StreamMode::Hybrid { ram_budget_mib } => {
            // Pin layers 0..K up to `ram_budget_mib` (reserving 2x max_layer for ping-pong + 64 MiB overhead)!
            let budget_bytes = ram_budget_mib * 1024 * 1024;
            let reserve = handle.manifest.max_layer_raw_bytes * 2 + 64 * 1024 * 1024;
            let avail = budget_bytes.saturating_sub(reserve);
            let mut used = 0usize;
            for l in 0..nl {
                let sz = handle.manifest.layer_chunks[l].raw_len as usize;
                if used + sz <= avail {
                    let mut buf = Vec::new();
                    read_chunk_into(&handle.file, handle.payload_base_offset, &handle.manifest.layer_chunks[l], &mut buf, &mut comp_tmp, false)?;
                    resident_layers.push(buf);
                    used += sz;
                    pinned_layers += 1;
                } else {
                    break;
                }
            }
        }
    }

    let startup_ms = t_start.elapsed().as_secs_f64() * 1e3;

    let enc = tok.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?;
    let prompt_ids = enc.get_ids();

    let mut kv = KvCache::new(arch);
    let mut x = vec![0.0f32; h_dim];
    let mut xn = vec![0.0f32; h_dim];
    let mut q = vec![0.0f32; h_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut attn_out = vec![0.0f32; h_dim];
    let mut o_out = vec![0.0f32; h_dim];
    let mut gate = vec![0.0f32; inter];
    let mut up = vec![0.0f32; inter];
    let mut down = vec![0.0f32; h_dim];
    let mut scores = vec![0.0f32; prompt_ids.len() + max_tokens + 16];
    let mut logits = vec![0.0f32; arch.vocab_size];
    let mut q8_h = PreparedAct::new(h_dim);
    let mut q8_i = PreparedAct::new(inter);
    let mut gbp_h = GroupPreparedAct::new(h_dim, gs);
    let mut gbp_i = GroupPreparedAct::new(inter, gs);

    // Double-buffered ping-pong buffers for PreadRing / ZstdRing / Hybrid (allocated ONCE!)
    let mut ring_a = Vec::new();
    let mut ring_b = Vec::new();
    let mut lm_buf = Vec::new();
    let mut lm_comp_tmp = Vec::new();

    let exec_layer_buf = |l: usize,
                          pos: usize,
                          buf: &[u8],
                          x: &mut [f32],
                          xn: &mut [f32],
                          q: &mut [f32],
                          k: &mut [f32],
                          v: &mut [f32],
                          attn_out: &mut [f32],
                          o_out: &mut [f32],
                          gate: &mut [f32],
                          up: &mut [f32],
                          down: &mut [f32],
                          scores: &mut [f32],
                          q8_h: &mut PreparedAct,
                          q8_i: &mut PreparedAct,
                          gbp_h: &mut GroupPreparedAct,
                          gbp_i: &mut GroupPreparedAct,
                          kv: &mut KvCache| {
        let ly = parse_borrowed_layer(buf);
        let cos_row = &rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &rope_sin[pos * half..(pos + 1) * half];
        let seq_len = pos + 1;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        rms_norm(x, ly.input_norm, eps, xn);
        match ly.q_proj {
            BorrowedOp::Q4Repack { .. } => q8_h.prepare_q8(xn),
            BorrowedOp::GroupBp { .. } => { gbp_h.prepare(xn, gs); gbp_h.ensure_i16_lut(); }
        }
        exec_borrowed_op(&ly.q_proj, q8_h, gbp_h, q, &pool);
        exec_borrowed_op(&ly.k_proj, q8_h, gbp_h, k, &pool);
        exec_borrowed_op(&ly.v_proj, q8_h, gbp_h, v, &pool);
        if let Some(b) = ly.q_bias { for i in 0..h_dim { q[i] += b[i]; } }
        if let Some(b) = ly.k_bias { for i in 0..kv_dim { k[i] += b[i]; } }
        if let Some(b) = ly.v_bias { for i in 0..kv_dim { v[i] += b[i]; } }

        apply_rope(q, n_heads, head_dim, cos_row, sin_row);
        apply_rope(k, n_kv, head_dim, cos_row, sin_row);
        kv.k[l].extend_from_slice(k);
        kv.v[l].extend_from_slice(v);

        attn_out.fill(0.0);
        for h in 0..n_heads {
            let kvh = h / gqa;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kh = &kv.k[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                let s = dot_f32_avx2(qh, kh) * inv_sqrt_d;
                scores[t] = s;
                if s > max_s { max_s = s; }
            }
            let mut sum_e = 0.0f32;
            for t in 0..seq_len {
                let e = (scores[t] - max_s).exp();
                scores[t] = e;
                sum_e += e;
            }
            let inv_e = 1.0 / sum_e;
            let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            for t in 0..seq_len {
                let w = scores[t] * inv_e;
                let vh = &kv.v[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                axpy_f32_avx2(oh, vh, w);
            }
        }

        match ly.o_proj {
            BorrowedOp::Q4Repack { .. } => q8_h.prepare_q8(attn_out),
            BorrowedOp::GroupBp { .. } => { gbp_h.prepare(attn_out, gs); gbp_h.ensure_i16_lut(); }
        }
        exec_borrowed_op(&ly.o_proj, q8_h, gbp_h, o_out, &pool);
        for i in 0..h_dim { x[i] += o_out[i]; }

        rms_norm(x, ly.post_norm, eps, xn);
        match ly.gate_proj {
            BorrowedOp::Q4Repack { .. } => q8_h.prepare_q8(xn),
            BorrowedOp::GroupBp { .. } => { gbp_h.prepare(xn, gs); gbp_h.ensure_i16_lut(); }
        }
        exec_borrowed_op(&ly.gate_proj, q8_h, gbp_h, gate, &pool);
        exec_borrowed_op(&ly.up_proj, q8_h, gbp_h, up, &pool);
        for i in 0..inter {
            let g = gate[i];
            gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        if let Some(signs) = ly.down_signs {
            for i in 0..inter { gate[i] *= signs[i]; }
            let blk = largest_pow2_divisor(inter).min(256);
            fwht_block_inplace(gate, blk);
        }
        match ly.down_proj {
            BorrowedOp::Q4Repack { .. } => q8_i.prepare_q8(gate),
            BorrowedOp::GroupBp { .. } => { gbp_i.prepare(gate, gs); gbp_i.ensure_i16_lut(); }
        }
        exec_borrowed_op(&ly.down_proj, q8_i, gbp_i, down, &pool);
        for i in 0..h_dim { x[i] += down[i]; }
    };

    let mut run_one_token = |tid: u32, pos: usize, need_logits: bool| -> Result<Option<u32>> {
        read_single_embed_row(&handle, tid, &mut x)?;
        match mode {
            StreamMode::Resident => {
                for l in 0..nl {
                    exec_layer_buf(l, pos, &resident_layers[l], &mut x, &mut xn, &mut q, &mut k, &mut v, &mut attn_out, &mut o_out, &mut gate, &mut up, &mut down, &mut scores, &mut q8_h, &mut q8_i, &mut gbp_h, &mut gbp_i, &mut kv);
                }
            }
            StreamMode::MmapEvict => {
                let base = handle.payload_base_offset as usize;
                for l in 0..nl {
                    let cref = &handle.manifest.layer_chunks[l];
                    let off = base + cref.offset as usize;
                    let len = cref.raw_len as usize;
                    if l + 1 < nl {
                        let nc = &handle.manifest.layer_chunks[l + 1];
                        unsafe {
                            libc::madvise(
                                (mmap_ptr as *mut u8).add(base + nc.offset as usize) as *mut libc::c_void,
                                nc.raw_len as usize,
                                libc::MADV_WILLNEED,
                            );
                        }
                    }
                    let sl = unsafe { std::slice::from_raw_parts((mmap_ptr as *const u8).add(off), len) };
                    exec_layer_buf(l, pos, sl, &mut x, &mut xn, &mut q, &mut k, &mut v, &mut attn_out, &mut o_out, &mut gate, &mut up, &mut down, &mut scores, &mut q8_h, &mut q8_i, &mut gbp_h, &mut gbp_i, &mut kv);
                    unsafe {
                        libc::madvise(
                            (mmap_ptr as *mut u8).add(off) as *mut libc::c_void,
                            len,
                            libc::MADV_DONTNEED,
                        );
                    }
                }
            }
            StreamMode::PreadRing | StreamMode::ZstdRing | StreamMode::Hybrid { .. } => {
                for l in 0..pinned_layers {
                    exec_layer_buf(l, pos, &resident_layers[l], &mut x, &mut xn, &mut q, &mut k, &mut v, &mut attn_out, &mut o_out, &mut gate, &mut up, &mut down, &mut scores, &mut q8_h, &mut q8_i, &mut gbp_h, &mut gbp_i, &mut kv);
                }
                if pinned_layers < nl {
                    read_chunk_into(&handle.file, handle.payload_base_offset, &handle.manifest.layer_chunks[pinned_layers], &mut ring_a, &mut comp_tmp, drop_page_cache)?;
                    for l in pinned_layers..nl {
                        let has_next = l + 1 < nl;
                        let io_handle = if has_next {
                            let h_clone = Arc::clone(&handle);
                            let mut next_buf = std::mem::take(&mut ring_b);
                            let mut next_tmp = std::mem::take(&mut comp_tmp);
                            Some(std::thread::spawn(move || -> Result<(Vec<u8>, Vec<u8>)> {
                                read_chunk_into(&h_clone.file, h_clone.payload_base_offset, &h_clone.manifest.layer_chunks[l + 1], &mut next_buf, &mut next_tmp, drop_page_cache)?;
                                Ok((next_buf, next_tmp))
                            }))
                        } else {
                            None
                        };
                        exec_layer_buf(l, pos, &ring_a, &mut x, &mut xn, &mut q, &mut k, &mut v, &mut attn_out, &mut o_out, &mut gate, &mut up, &mut down, &mut scores, &mut q8_h, &mut q8_i, &mut gbp_h, &mut gbp_i, &mut kv);
                        if let Some(jh) = io_handle {
                            let (nb, nt) = jh.join().unwrap()?;
                            ring_b = std::mem::replace(&mut ring_a, nb);
                            comp_tmp = nt;
                        }
                    }
                }
            }
        }
        kv.len = pos + 1;
        if need_logits {
            rms_norm(&x, &handle.manifest.final_norm, eps, &mut xn);
            q8_h.prepare_q8(&xn);
            match mode {
                StreamMode::Resident => {
                    let mut p = 0;
                    let op = parse_borrowed_op(resident_lm_head.as_ref().unwrap(), &mut p);
                    exec_borrowed_op(&op, &q8_h, &gbp_h, &mut logits, &pool);
                }
                StreamMode::MmapEvict => {
                    let c = &handle.manifest.lm_head_chunk;
                    let off = handle.payload_base_offset as usize + c.offset as usize;
                    let len = c.raw_len as usize;
                    let sl = unsafe { std::slice::from_raw_parts((mmap_ptr as *const u8).add(off), len) };
                    let mut p = 0;
                    let op = parse_borrowed_op(sl, &mut p);
                    exec_borrowed_op(&op, &q8_h, &gbp_h, &mut logits, &pool);
                    unsafe {
                        libc::madvise((mmap_ptr as *mut u8).add(off) as *mut libc::c_void, len, libc::MADV_DONTNEED);
                    }
                }
                _ => {
                    read_chunk_into(&handle.file, handle.payload_base_offset, &handle.manifest.lm_head_chunk, &mut lm_buf, &mut lm_comp_tmp, drop_page_cache)?;
                    let mut p = 0;
                    let op = parse_borrowed_op(&lm_buf, &mut p);
                    exec_borrowed_op(&op, &q8_h, &gbp_h, &mut logits, &pool);
                    lm_buf.clear();
                    lm_buf.shrink_to_fit();
                }
            }
            return Ok(Some(argmax_f32(&logits)));
        }
        Ok(None)
    };

    let t_pref = Instant::now();
    let mut next = 0u32;
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        if let Some(tok_id) = run_one_token(tid, pos, pos + 1 == prompt_ids.len())? {
            next = tok_id;
        }
    }
    let ttft_ms = t_pref.elapsed().as_secs_f64() * 1e3;

    let mut gen_ids = Vec::with_capacity(max_tokens);
    gen_ids.push(next);

    let t_dec = Instant::now();
    for step in 1..max_tokens {
        if next == arch.eos_token_id {
            break;
        }
        next = run_one_token(next, prompt_ids.len() - 1 + step, true)?.unwrap();
        gen_ids.push(next);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let decode_tps = if gen_ids.len() > 1 {
        (gen_ids.len() - 1) as f64 / dec_s.max(1e-9)
    } else {
        0.0
    };

    let (hwm, rss) = process_rss_bytes();
    if !mmap_ptr.is_null() {
        unsafe { libc::munmap(mmap_ptr, mmap_len); }
    }

    let streamed_bytes: usize = match mode {
        StreamMode::Resident => 0,
        StreamMode::Hybrid { .. } => {
            handle.manifest.layer_chunks[pinned_layers..].iter().map(|c| c.stored_len as usize).sum::<usize>()
                + handle.manifest.lm_head_chunk.stored_len as usize
        }
        _ => {
            handle.manifest.layer_chunks.iter().map(|c| c.stored_len as usize).sum::<usize>()
                + handle.manifest.lm_head_chunk.stored_len as usize
        }
    };
    let text = tok.decode(&gen_ids, true).map_err(|e| anyhow::anyhow!("{e}"))?;

    Ok(StreamBenchResult {
        model: arch.model_id.clone(),
        mode: format!("{mode:?}"),
        weight_mode: format!("{:?}", handle.manifest.weight_mode),
        file_mib: handle.file_bytes as f64 / 1048576.0,
        max_layer_mib: handle.manifest.max_layer_raw_bytes as f64 / 1048576.0,
        pinned_layers,
        total_layers: nl,
        startup_ms,
        ttft_ms,
        decode_tps,
        peak_rss_mib: hwm as f64 / 1048576.0,
        current_rss_mib: rss as f64 / 1048576.0,
        bytes_streamed_per_token_mib: streamed_bytes as f64 / 1048576.0,
        effective_stream_gbs: (streamed_bytes as f64 * decode_tps) / 1e9,
        generated_text: text.replace('\n', " "),
    })
}
