//! §9 Experiment E Runtime: Exact Entropy-Coded Q4 Streaming Executors + Heterogeneous Dispatch.

use crate::baselines::{ActQ8, Q4Interleaved, matvec_q4_q8_avx2, matvec_q4_q8_prequant_avx2};
use crate::exec_b::exec_vq_2x4_simd_avx2;
use crate::exec_c::{exec_bitplane_avx2_i8_fast, exec_bitplane_avx2_i16_exact};
use crate::exec_d::LowRankRuntime;
use model_compiler::exp_b_dict::VqDict2x4Simd;
use model_compiler::exp_c_bitplane::BitplaneMatrix;
use model_compiler::exp_e_superopt::{BackendKind, EntropyQ4Huffman, EntropyQ4Zstd};
use model_compiler::weights::Q4_BLOCK;

/// Execute Exact Canonical-Huffman Compressed Q4 Matrix via chunked streaming decode into L1 scratch!
/// Output is 100% BIT-EXACT to `Q4_0 × Q8_0`!
pub fn exec_entropy_q4_huffman(h: &EntropyQ4Huffman, x: &[f32], y: &mut [f32]) {
    let xq = ActQ8::quantize(x);
    let nb = h.n_blocks;
    let chunk_rows = h.chunk_rows;
    let n_chunks = h.rows.div_ceil(chunk_rows);

    // Scratch buffer fits in L1/L2: `chunk_rows * nb * 18` bytes
    let mut chunk_q4 = Q4Interleaved {
        rows: chunk_rows,
        cols: h.cols,
        n_blocks: nb,
        data: vec![0u8; chunk_rows * nb * 18],
    };

    let lut = &h.decode_lut;
    for ci in 0..n_chunks {
        let r0 = ci * chunk_rows;
        let nr = (h.rows - r0).min(chunk_rows);
        chunk_q4.rows = nr;

        let bs = &h.bitstream[h.chunk_offsets[ci] as usize..h.chunk_offsets[ci + 1] as usize];
        let mut byte_pos = 0usize;
        let mut bit_off = 0u32; // bits already consumed from bs[byte_pos] (0..8)

        let mut dst_pos = 0usize;
        for rr in 0..nr {
            let r = r0 + rr;
            for b in 0..nb {
                let sc_bytes = h.scales[r * nb + b].to_le_bytes();
                chunk_q4.data[dst_pos] = sc_bytes[0];
                chunk_q4.data[dst_pos + 1] = sc_bytes[1];
                dst_pos += 2;

                // Decode 32 Q4 nibbles via O(1) 256-entry L1 LUT
                let mut syms = [0u8; 32];
                for s in &mut syms {
                    let b0 = unsafe { *bs.get_unchecked(byte_pos) } as u16;
                    let b1 = unsafe { *bs.get_unchecked(byte_pos + 1) } as u16;
                    let peek8 = (((b0 << 8) | b1) >> (8 - bit_off)) as u8;
                    let (sym, len) = unsafe { *lut.get_unchecked(peek8 as usize) };
                    *s = sym;
                    bit_off += len as u32;
                    byte_pos += (bit_off >> 3) as usize;
                    bit_off &= 7;
                }
                for j in 0..16 {
                    chunk_q4.data[dst_pos + j] = (syms[j] & 0x0F) | ((syms[j + 16] & 0x0F) << 4);
                }
                dst_pos += 16;
            }
        }
        matvec_q4_q8_prequant_avx2(&chunk_q4, &xq, &mut y[r0..r0 + nr], false);
    }
}

/// Execute Exact Zstd-Compressed Q4 Matrix via row-chunked decompression into L1/L2 scratch!
/// Output is 100% BIT-EXACT to `Q4_0 × Q8_0`!
pub fn exec_entropy_q4_zstd(z: &EntropyQ4Zstd, x: &[f32], y: &mut [f32]) {
    let xq = ActQ8::quantize(x);
    let nb = z.n_blocks;
    let chunk_rows = z.chunk_rows;
    let max_raw = chunk_rows * nb * 18;
    let mut raw_buf = vec![0u8; max_raw];
    let mut chunk_q4 = Q4Interleaved {
        rows: chunk_rows,
        cols: z.cols,
        n_blocks: nb,
        data: vec![0u8; max_raw],
    };

    for (ci, comp) in z.chunks.iter().enumerate() {
        let r0 = ci * chunk_rows;
        let nr = (z.rows - r0).min(chunk_rows);
        let need = nr * nb * 18;
        let written = zstd::bulk::decompress_to_buffer(comp, &mut raw_buf[..need]).expect("zstd dec");
        debug_assert_eq!(written, need);

        let scale_bytes = nr * nb * 2;
        let mut dst = 0usize;
        for rb in 0..(nr * nb) {
            chunk_q4.data[dst] = raw_buf[rb * 2];
            chunk_q4.data[dst + 1] = raw_buf[rb * 2 + 1];
            let qoff = scale_bytes + rb * 16;
            chunk_q4.data[dst + 2..dst + 18].copy_from_slice(&raw_buf[qoff..qoff + 16]);
            dst += 18;
        }
        chunk_q4.rows = nr;
        matvec_q4_q8_prequant_avx2(&chunk_q4, &xq, &mut y[r0..r0 + nr], false);
    }
}

/// Unified heterogeneous runtime matrix dispatched by the Experiment E superoptimizer!
pub enum CompiledMatrix {
    Q4Avx2(Q4Interleaved),
    Bitplane4Exact(BitplaneMatrix),
    Bitplane4Tmac(BitplaneMatrix),
    Bitplane3Tmac(BitplaneMatrix),
    EntropyHuffman(EntropyQ4Huffman),
    EntropyZstd(EntropyQ4Zstd),
    LowRank(LowRankRuntime),
    Vq2x4Simd(VqDict2x4Simd),
}

impl CompiledMatrix {
    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Q4Avx2(_) => BackendKind::Q4Avx2,
            Self::Bitplane4Exact(_) => BackendKind::Bitplane4ExactAvx2,
            Self::Bitplane4Tmac(_) => BackendKind::Bitplane4TmacI8Avx2,
            Self::Bitplane3Tmac(_) => BackendKind::Bitplane3TmacI8Avx2,
            Self::EntropyHuffman(_) => BackendKind::EntropyQ4Huffman,
            Self::EntropyZstd(_) => BackendKind::EntropyQ4Zstd,
            Self::LowRank(_) => BackendKind::LowRankQ4,
            Self::Vq2x4Simd(_) => BackendKind::Vq2x4SimdAvx2,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Q4Avx2(m) => m.rows,
            Self::Bitplane4Exact(m) | Self::Bitplane4Tmac(m) | Self::Bitplane3Tmac(m) => m.rows,
            Self::EntropyHuffman(m) => m.rows,
            Self::EntropyZstd(m) => m.rows,
            Self::LowRank(m) => m.rows,
            Self::Vq2x4Simd(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q4Avx2(m) => m.cols,
            Self::Bitplane4Exact(m) | Self::Bitplane4Tmac(m) | Self::Bitplane3Tmac(m) => m.cols,
            Self::EntropyHuffman(m) => m.cols,
            Self::EntropyZstd(m) => m.cols,
            Self::LowRank(m) => m.cols,
            Self::Vq2x4Simd(m) => m.cols,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Q4Avx2(m) => m.bytes(),
            Self::Bitplane4Exact(m) | Self::Bitplane4Tmac(m) | Self::Bitplane3Tmac(m) => m.total_bytes(),
            Self::EntropyHuffman(m) => m.total_bytes(),
            Self::EntropyZstd(m) => m.total_bytes(),
            Self::LowRank(m) => m.total_bytes(),
            Self::Vq2x4Simd(m) => m.total_bytes(),
        }
    }

    pub fn scratch_bytes(&self) -> usize {
        match self {
            Self::Q4Avx2(m) => m.cols + m.n_blocks * 4,
            Self::Bitplane4Exact(m) => m.n_blocks * (8 * 32 + 4),
            Self::Bitplane4Tmac(m) | Self::Bitplane3Tmac(m) => m.n_blocks * (8 * 16 + 4),
            Self::EntropyHuffman(m) => m.chunk_rows * m.n_blocks * 18 + 512,
            Self::EntropyZstd(m) => m.chunk_rows * m.n_blocks * 36,
            Self::LowRank(m) => m.scratch_bytes() + m.cols,
            Self::Vq2x4Simd(m) => m.n_groups * 36,
        }
    }

    #[inline]
    pub fn matvec(&self, x: &[f32], y: &mut [f32], multithreaded: bool) {
        match self {
            Self::Q4Avx2(m) => matvec_q4_q8_avx2(m, x, y, multithreaded),
            Self::Bitplane4Exact(m) => exec_bitplane_avx2_i16_exact(m, x, y, multithreaded),
            Self::Bitplane4Tmac(m) | Self::Bitplane3Tmac(m) => {
                exec_bitplane_avx2_i8_fast(m, x, y, multithreaded)
            }
            Self::EntropyHuffman(m) => exec_entropy_q4_huffman(m, x, y),
            Self::EntropyZstd(m) => exec_entropy_q4_zstd(m, x, y),
            Self::LowRank(m) => m.exec(x, y, multithreaded),
            Self::Vq2x4Simd(m) => exec_vq_2x4_simd_avx2(m, x, y),
        }
    }

    pub fn q4_block_size() -> usize {
        Q4_BLOCK
    }
}
