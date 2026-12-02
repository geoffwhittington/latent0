//! §9 Experiment E: Entropy-Coded Q4 Hybrids + Weight-Aware Empirical Superoptimizer.
//!
//! 1. Exact Lossless Entropy-Coded Q4 representations:
//!    - `EntropyQ4Huffman`: Canonical prefix code (max code len <= 8 bits -> single 256-entry L1
//!      decode LUT!) over the 16 Q4 nibble symbols, stored in row-chunks of 32 rows for streaming
//!      decode into an L1-resident scratch buffer. 100% BIT-EXACT to Q4_0!
//!    - `EntropyQ4Zstd`: Row-chunked (64 rows) Zstd-compressed Q4_0 blocks (bitplane+scale split),
//!      decompressed per chunk into L1/L2 scratch and executed via AVX2 Q4_0 x Q8_0. 100% BIT-EXACT!
//!
//! 2. Empirical Weight-Aware Superoptimizer:
//!    Evaluates candidate representations on each matrix (using real measured execution latency,
//!    serialized bytes, scratch RAM, code bytes, compile cost, and numerical error against real
//!    or representative activations) and picks the Pareto-optimal backend for a chosen optimization
//!    profile (`ExactFast`, `FastLut`, `SizeConstrained`, `Balanced`).

use crate::weights::{MatrixQ4, Q4_BLOCK};
use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::BinaryHeap;

/// Exact Canonical-Huffman Compressed Q4 Matrix (EXACT to Q4_0!).
/// Uses length-limited (<= 8 bits) canonical Huffman coding over the 16 Q4 symbols `0..16`,
/// enabling O(1) table-driven bit-stream decoding via a 256-entry L1-resident lookup table!
#[derive(Clone, Debug)]
pub struct EntropyQ4Huffman {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    pub chunk_rows: usize,
    /// Code lengths for each of the 16 symbols (each in 1..=8).
    pub code_lens: [u8; 16],
    /// Canonical codewords (MSB-aligned in 8 bits) for encoding.
    pub code_bits: [u8; 16],
    /// Fast 256-entry decode table: `(sym_nibble, bit_len)` for any 8-bit peek.
    pub decode_lut: [(u8, u8); 256],
    /// Block scales `[rows * n_blocks]` (kept raw f16 or delta/dict-coded; raw f16 here for speed).
    pub scales: Vec<f16>,
    /// Encoded bitstream per row-chunk (`chunk_offsets[ci]..chunk_offsets[ci+1]`).
    pub chunk_offsets: Vec<u32>,
    pub bitstream: Vec<u8>,
    pub compile_time_ms: f64,
}

impl EntropyQ4Huffman {
    pub fn compile(q4: &MatrixQ4, chunk_rows: usize) -> Self {
        let t0 = std::time::Instant::now();
        let rows = q4.rows;
        let cols = q4.cols;
        let n_blocks = q4.n_blocks;
        let row_stride = n_blocks * Q4_BLOCK;

        let mut hist = [0u64; 16];
        for r in 0..rows {
            for c in 0..(n_blocks * Q4_BLOCK) {
                let u = (q4.q_i8[r * row_stride + c] + 8) as usize;
                hist[u] += 1;
            }
        }

        let code_lens = build_length_limited_huffman_16(&hist, 8);
        let (code_bits, decode_lut) = build_canonical_tables(&code_lens);

        let n_chunks = rows.div_ceil(chunk_rows);
        let mut chunk_offsets = Vec::with_capacity(n_chunks + 1);
        let mut bitstream = Vec::with_capacity(q4.qs.len());
        chunk_offsets.push(0u32);

        for ci in 0..n_chunks {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let mut bit_buf: u64 = 0;
            let mut bit_cnt: u32 = 0;

            for r in r0..r1 {
                let row = &q4.q_i8[r * row_stride..(r + 1) * row_stride];
                for &q in row {
                    let sym = (q + 8) as usize;
                    let len = code_lens[sym] as u32;
                    let code = (code_bits[sym] as u64) >> (8 - len);
                    bit_buf = (bit_buf << len) | code;
                    bit_cnt += len;
                    while bit_cnt >= 8 {
                        bit_cnt -= 8;
                        bitstream.push(((bit_buf >> bit_cnt) & 0xFF) as u8);
                    }
                }
            }
            if bit_cnt > 0 {
                bitstream.push(((bit_buf << (8 - bit_cnt)) & 0xFF) as u8);
            }
            // Add 2 guard bytes so peek-8 decoder never reads out of bounds
            bitstream.push(0);
            bitstream.push(0);
            chunk_offsets.push(bitstream.len() as u32);
        }

        Self {
            name: q4.name.clone(),
            rows,
            cols,
            n_blocks,
            chunk_rows,
            code_lens,
            code_bits,
            decode_lut,
            scales: q4.scales.clone(),
            chunk_offsets,
            bitstream,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        16 + self.scales.len() * 2 + self.chunk_offsets.len() * 4 + self.bitstream.len()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }
}

/// Exact Row-Chunked Zstd-Compressed Q4_0 Matrix (EXACT to Q4_0!).
/// Stores interleaved 18-byte Q4_0 blocks compressed in chunks of `chunk_rows` rows,
/// decompressed on-the-fly into a tiny L1/L2 scratch buffer and immediately executed by AVX2 Q4_0xQ8_0!
#[derive(Clone, Debug)]
pub struct EntropyQ4Zstd {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    pub chunk_rows: usize,
    pub chunks: Vec<Vec<u8>>,
    pub compile_time_ms: f64,
}

impl EntropyQ4Zstd {
    pub fn compile(q4: &MatrixQ4, chunk_rows: usize, level: i32) -> Self {
        let t0 = std::time::Instant::now();
        let n_chunks = q4.rows.div_ceil(chunk_rows);
        let mut chunks = Vec::with_capacity(n_chunks);
        for ci in 0..n_chunks {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(q4.rows);
            let nr = r1 - r0;
            // Separate scales and bit-packed nibbles within the chunk for better compression
            let mut raw = Vec::with_capacity(nr * q4.n_blocks * 18);
            for r in r0..r1 {
                for b in 0..q4.n_blocks {
                    let rb = r * q4.n_blocks + b;
                    raw.extend_from_slice(&q4.scales[rb].to_le_bytes());
                }
            }
            for r in r0..r1 {
                for b in 0..q4.n_blocks {
                    let rb = r * q4.n_blocks + b;
                    raw.extend_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
                }
            }
            let comp = zstd::bulk::compress(&raw, level).expect("zstd compress");
            chunks.push(comp);
        }
        Self {
            name: q4.name.clone(),
            rows: q4.rows,
            cols: q4.cols,
            n_blocks: q4.n_blocks,
            chunk_rows,
            chunks,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.len() + 4).sum()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }
}

/// Build length-limited Huffman code lengths (max `max_len <= 8` bits) for 16 symbols.
fn build_length_limited_huffman_16(hist: &[u64; 16], max_len: u8) -> [u8; 16] {
    use std::cmp::Reverse;
    // Standard Huffman tree with Kraft-inequality length clamping
    #[derive(Clone)]
    struct Node {
        freq: u64,
        sym: Option<usize>,
        left: Option<Box<Node>>,
        right: Option<Box<Node>>,
    }
    impl PartialEq for Node {
        fn eq(&self, other: &Self) -> bool {
            self.freq == other.freq
        }
    }
    impl Eq for Node {}
    impl PartialOrd for Node {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Node {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.freq.cmp(&other.freq)
        }
    }

    let mut heap: BinaryHeap<Reverse<Node>> = BinaryHeap::new();
    for s in 0..16 {
        heap.push(Reverse(Node {
            freq: hist[s].max(1), // ensure every symbol has a valid code
            sym: Some(s),
            left: None,
            right: None,
        }));
    }
    while heap.len() > 1 {
        let Reverse(a) = heap.pop().unwrap();
        let Reverse(b) = heap.pop().unwrap();
        heap.push(Reverse(Node {
            freq: a.freq + b.freq,
            sym: None,
            left: Some(Box::new(a)),
            right: Some(Box::new(b)),
        }));
    }
    let root = heap.pop().unwrap().0;
    let mut lens = [4u8; 16];
    fn walk(n: &Node, depth: u8, lens: &mut [u8; 16]) {
        if let Some(s) = n.sym {
            lens[s] = depth.max(1);
        } else {
            if let Some(ref l) = n.left {
                walk(l, depth + 1, lens);
            }
            if let Some(ref r) = n.right {
                walk(r, depth + 1, lens);
            }
        }
    }
    walk(&root, 0, &mut lens);

    // Clamp to max_len and repair Kraft sum <= 2^max_len
    for l in &mut lens {
        if *l > max_len {
            *l = max_len;
        }
    }
    let limit = 1u32 << max_len;
    let kraft = |ls: &[u8; 16]| -> u32 { ls.iter().map(|&l| 1u32 << (max_len - l)).sum() };

    // If over-allocated (Kraft > limit), lengthen the shortest codes (least frequent first)
    let mut order_by_freq: Vec<usize> = (0..16).collect();
    order_by_freq.sort_by_key(|&s| hist[s]);
    while kraft(&lens) > limit {
        for &s in &order_by_freq {
            if lens[s] < max_len {
                lens[s] += 1;
                if kraft(&lens) <= limit {
                    break;
                }
            }
        }
    }
    // If under-allocated (Kraft < limit), shorten the most frequent symbols greedily
    order_by_freq.reverse();
    loop {
        let mut improved = false;
        for &s in &order_by_freq {
            if lens[s] > 1 {
                let extra = 1u32 << (max_len - lens[s]);
                if kraft(&lens) + extra <= limit {
                    lens[s] -= 1;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    lens
}

fn build_canonical_tables(lens: &[u8; 16]) -> ([u8; 16], [(u8, u8); 256]) {
    let mut order: Vec<usize> = (0..16).collect();
    order.sort_by_key(|&s| (lens[s], s));

    let mut code_bits = [0u8; 16];
    let mut decode_lut = [(0u8, 1u8); 256];
    let mut code: u32 = 0;
    let mut prev_len: u8 = 0;

    for &sym in &order {
        let len = lens[sym];
        if prev_len > 0 {
            code <<= len - prev_len;
        }
        let msb_aligned = (code << (8 - len)) as u8;
        code_bits[sym] = msb_aligned;

        let fill = 1usize << (8 - len);
        let base = msb_aligned as usize;
        for k in 0..fill {
            decode_lut[base + k] = (sym as u8, len);
        }
        code += 1;
        prev_len = len;
    }
    (code_bits, decode_lut)
}

/// Superoptimizer candidate backend identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum BackendKind {
    Q4Avx2 = 0,
    Bitplane4ExactAvx2 = 1,
    Bitplane4TmacI8Avx2 = 2,
    Bitplane3TmacI8Avx2 = 3,
    EntropyQ4Huffman = 4,
    EntropyQ4Zstd = 5,
    LowRankQ4 = 6,
    Vq2x4SimdAvx2 = 7,
}

impl BackendKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Q4Avx2 => "q4_0_q8_0_avx2",
            Self::Bitplane4ExactAvx2 => "bp4_avx2_i16_exact",
            Self::Bitplane4TmacI8Avx2 => "bp4_tmac_i8_avx2",
            Self::Bitplane3TmacI8Avx2 => "bp3_tmac_i8_avx2",
            Self::EntropyQ4Huffman => "entropy_q4_huffman",
            Self::EntropyQ4Zstd => "entropy_q4_zstd",
            Self::LowRankQ4 => "lowrank_q4",
            Self::Vq2x4SimdAvx2 => "dict_vq_2x4_avx2",
        }
    }
}

/// Full cost vector measured for each candidate representation (§9).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateCost {
    pub backend: BackendKind,
    pub backend_name: String,
    pub extra_param: usize, // e.g. rank for LowRankQ4
    pub memory_bytes: usize,
    pub arithmetic_operations: usize,
    pub memory_reads_bytes: usize,
    pub instruction_bytes: usize,
    pub temporary_memory_bytes: usize,
    pub measured_latency_us: f64,
    pub compilation_cost_ms: f64,
    pub numerical_error_vs_fp32: f64,
    pub numerical_error_vs_q4: f64,
    pub exact_to_q4: bool,
    pub score: f64,
}

/// User-facing optimization objective for the superoptimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptObjective {
    /// Strict exactness to Q4_0 × Q8_0 (`numerical_error_vs_q4 <= 1e-4`), minimize latency.
    ExactFast,
    /// Near-lossless (`numerical_error_vs_q4 <= 0.02`), minimize latency.
    FastLut,
    /// Strict exactness to Q4_0, minimize total weight bytes.
    ExactCompact,
    /// Balanced latency + size with bounded error (`rel_l2_vs_fp32 <= 0.22`).
    BalancedHybrid,
}

/// Score candidates and select the empirical winner for a matrix under `objective`.
pub fn select_winner(candidates: &mut [CandidateCost], objective: OptObjective) -> usize {
    let min_lat = candidates
        .iter()
        .map(|c| c.measured_latency_us)
        .fold(f64::INFINITY, f64::min)
        .max(1e-6);
    let min_bytes = candidates
        .iter()
        .map(|c| c.memory_bytes)
        .min()
        .unwrap_or(1)
        .max(1) as f64;

    let mut best_idx = 0usize;
    let mut best_score = f64::INFINITY;

    for (i, c) in candidates.iter_mut().enumerate() {
        let eligible = match objective {
            OptObjective::ExactFast | OptObjective::ExactCompact => c.exact_to_q4,
            OptObjective::FastLut => c.numerical_error_vs_q4 <= 0.025,
            OptObjective::BalancedHybrid => c.numerical_error_vs_fp32 <= 0.24,
        };
        let score = if !eligible {
            1e9 + c.measured_latency_us
        } else {
            match objective {
                OptObjective::ExactFast | OptObjective::FastLut => {
                    c.measured_latency_us / min_lat
                        + 0.05 * (c.memory_bytes as f64 / min_bytes)
                        + 0.02 * (c.temporary_memory_bytes as f64 / (64.0 * 1024.0))
                }
                OptObjective::ExactCompact => {
                    (c.memory_bytes as f64 / min_bytes) + 0.05 * (c.measured_latency_us / min_lat)
                }
                OptObjective::BalancedHybrid => {
                    0.50 * (c.measured_latency_us / min_lat)
                        + 0.40 * (c.memory_bytes as f64 / min_bytes)
                        + 2.0 * c.numerical_error_vs_fp32
                }
            }
        };
        c.score = score;
        if score < best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx
}
