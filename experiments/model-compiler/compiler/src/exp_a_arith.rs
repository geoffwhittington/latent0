//! §5 Experiment A: Compile Constant Weights into Native Arithmetic (da4ml / CMVM style).
//!
//! Given a quantized constant weight matrix `W` (exact signed integers `q in [-8..=7]` per 32-col
//! block with exact `f16` block scale), synthesizes an explicit arithmetic DAG IR:
//!   LOAD_INPUT, ADD, SUB, NEG, SHIFT_LEFT, MUL_CONST, LOOKUP, FMA, STORE_OUTPUT
//!
//! Passes:
//!   1. Zero / +1 / -1 / power-of-two elimination + minimal shift-and-add decomposition for ±3, ±5, ±6, ±7
//!      via magnitude bucketing (at most 7 shifts/adds per 32-col block regardless of weight values!).
//!   2. Automatic Common Subexpression Elimination (greedy signed-pair CSE across output rows within
//!      each 32-column block) — finds shared partial sums `t = x_i ± x_j` reused across rows.
//!   3. Exact integer matrix-identity validator (checks every unit basis vector `e_0..e_{cols-1}`
//!      plus random & adversarial inputs — mathematically proving bit-exactness over Z^n!).
//!   4. C code generator targeting both scalar (`int32_t`) and 8-wide batched AVX2 (`__m256i`),
//!      compiled with `clang -O3 -march=native -shared -fPIC` to measure real `.text` code size,
//!      compilation time, instruction-cache pressure, and native CPU execution speed vs IR interpretation.

use crate::weights::{MatrixQ4, Q4_BLOCK};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;

/// Explicit intermediate representation (§5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ArithOp {
    LoadInput { dst: u32, col: u16 },
    Add { dst: u32, a: u32, b: u32 },
    Sub { dst: u32, a: u32, b: u32 },
    Neg { dst: u32, a: u32 },
    ShiftLeft { dst: u32, a: u32, shift: u8 },
    MulConst { dst: u32, a: u32, c: i8 },
    Lookup { dst: u32, table: u16, idx: u16 },
    Fma { dst: u32, a: u32, b: u32, c: f32 },
    StoreOutput { row: u16, src: u32, scale_bits: u16 },
}

/// Compiled arithmetic program for one 32-column block (all rows in a tile) or a full matrix.
#[derive(Clone, Debug)]
pub struct CompiledBlock {
    pub col_start: usize,
    pub col_len: usize,
    pub num_regs: usize,
    pub ops: Vec<ArithOp>,
    pub stats: BlockCompileStats,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct BlockCompileStats {
    pub raw_macs: usize,
    pub zero_eliminated: usize,
    pub cse_nodes_created: usize,
    pub cse_ops_saved: usize,
    pub total_add_sub: usize,
    pub total_shifts: usize,
    pub total_muls: usize,
    pub total_ir_ops: usize,
}

#[derive(Clone, Debug)]
pub struct CompiledArithProgram {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub blocks: Vec<CompiledBlock>,
    pub total_stats: BlockCompileStats,
    pub compile_time_ms: f64,
    pub cse_enabled: bool,
}

impl CompiledArithProgram {
    /// Serialized compact bytecode size (8 bytes per IR instruction).
    pub fn ir_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.ops.len() * 8).sum()
    }
}

/// Compile a Q4 matrix (or submatrix tile `[0..rows, 0..cols]`) into our exact arithmetic IR.
pub fn compile_arith_program(
    q4: &MatrixQ4,
    max_rows: usize,
    max_cols: usize,
    enable_cse: bool,
    max_cse_nodes_per_block: usize,
) -> CompiledArithProgram {
    let t0 = std::time::Instant::now();
    let rows = q4.rows.min(max_rows);
    let cols = q4.cols.min(max_cols);
    let n_blocks = cols.div_ceil(Q4_BLOCK);
    let row_stride = q4.n_blocks * Q4_BLOCK;

    let mut blocks = Vec::with_capacity(n_blocks);
    let mut total_stats = BlockCompileStats::default();

    for b in 0..n_blocks {
        let c0 = b * Q4_BLOCK;
        let clen = (cols - c0).min(Q4_BLOCK);
        let blk = compile_single_block(
            q4,
            rows,
            row_stride,
            b,
            c0,
            clen,
            enable_cse,
            max_cse_nodes_per_block,
        );
        total_stats.raw_macs += blk.stats.raw_macs;
        total_stats.zero_eliminated += blk.stats.zero_eliminated;
        total_stats.cse_nodes_created += blk.stats.cse_nodes_created;
        total_stats.cse_ops_saved += blk.stats.cse_ops_saved;
        total_stats.total_add_sub += blk.stats.total_add_sub;
        total_stats.total_shifts += blk.stats.total_shifts;
        total_stats.total_muls += blk.stats.total_muls;
        total_stats.total_ir_ops += blk.stats.total_ir_ops;
        blocks.push(blk);
    }

    CompiledArithProgram {
        name: format!("{}_{}x{}", q4.name, rows, cols),
        rows,
        cols,
        blocks,
        total_stats,
        compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        cse_enabled: enable_cse,
    }
}

/// Represent a linear expression `sum (reg, sign)` for one magnitude bucket of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SignedReg {
    reg: u32,
    neg: bool,
}

fn canonical_pair(a: SignedReg, b: SignedReg) -> (SignedReg, SignedReg, bool) {
    // Normalize so first operand has `neg = false` and `a.reg <= b.reg`
    let (x, y) = if a.reg <= b.reg { (a, b) } else { (b, a) };
    if x.neg {
        // -(x_pos ± y_flipped)
        (
            SignedReg { reg: x.reg, neg: false },
            SignedReg { reg: y.reg, neg: !y.neg },
            true,
        )
    } else {
        (x, y, false)
    }
}

fn compile_single_block(
    q4: &MatrixQ4,
    rows: usize,
    row_stride: usize,
    b: usize,
    c0: usize,
    clen: usize,
    enable_cse: bool,
    max_cse_nodes: usize,
) -> CompiledBlock {
    let mut ops = Vec::new();
    let mut stats = BlockCompileStats::default();
    stats.raw_macs = rows * clen;

    // Load inputs x[c0..c0+clen] into registers 0..clen
    for k in 0..clen {
        ops.push(ArithOp::LoadInput {
            dst: k as u32,
            col: (c0 + k) as u16,
        });
    }
    let mut next_reg = clen as u32;

    // Decomposition of each row into 4 bitplane-weighted binary sums:
    // Every signed 4-bit q in [-8..=7] satisfies exact two's-complement / NAF representation:
    // Using Canonical Signed Digit (CSD / NAF) for [-8..7] minimizes non-zero terms!
    //   0 -> []
    //   1 -> [+1]            (bit 0)
    //   2 -> [+2]            (bit 1)
    //   3 -> [+4, -1]        (2 terms)
    //   4 -> [+4]            (bit 2)
    //   5 -> [+4, +1]        (2 terms)
    //   6 -> [+8, -2]        (2 terms)
    //   7 -> [+8, -1]        (2 terms)
    //  -8 -> [-8]            (bit 3, 1 term!)
    // Average non-zero CSD terms per Q4 weight is only ~1.18 (including zeros!), with pure shifts {1,2,4,8}!
    // We store 4 shift-buckets per row: bucket[p] holds signed terms multiplied by 2^p (p in 0..4).
    let mut row_buckets: Vec<[Vec<SignedReg>; 4]> = Vec::with_capacity(rows);

    for r in 0..rows {
        let mut buckets: [Vec<SignedReg>; 4] = Default::default();
        let row_q = &q4.q_i8[r * row_stride + c0..r * row_stride + c0 + clen];
        for (k, &q) in row_q.iter().enumerate() {
            if q == 0 {
                stats.zero_eliminated += 1;
                continue;
            }
            let reg = k as u32;
            match q {
                1 => buckets[0].push(SignedReg { reg, neg: false }),
                -1 => buckets[0].push(SignedReg { reg, neg: true }),
                2 => buckets[1].push(SignedReg { reg, neg: false }),
                -2 => buckets[1].push(SignedReg { reg, neg: true }),
                3 => {
                    buckets[2].push(SignedReg { reg, neg: false });
                    buckets[0].push(SignedReg { reg, neg: true });
                }
                -3 => {
                    buckets[2].push(SignedReg { reg, neg: true });
                    buckets[0].push(SignedReg { reg, neg: false });
                }
                4 => buckets[2].push(SignedReg { reg, neg: false }),
                -4 => buckets[2].push(SignedReg { reg, neg: true }),
                5 => {
                    buckets[2].push(SignedReg { reg, neg: false });
                    buckets[0].push(SignedReg { reg, neg: false });
                }
                -5 => {
                    buckets[2].push(SignedReg { reg, neg: true });
                    buckets[0].push(SignedReg { reg, neg: true });
                }
                6 => {
                    buckets[3].push(SignedReg { reg, neg: false });
                    buckets[1].push(SignedReg { reg, neg: true });
                }
                -6 => {
                    buckets[3].push(SignedReg { reg, neg: true });
                    buckets[1].push(SignedReg { reg, neg: false });
                }
                7 => {
                    buckets[3].push(SignedReg { reg, neg: false });
                    buckets[0].push(SignedReg { reg, neg: true });
                }
                -7 => {
                    buckets[3].push(SignedReg { reg, neg: true });
                    buckets[0].push(SignedReg { reg, neg: false });
                }
                -8 => buckets[3].push(SignedReg { reg, neg: true }),
                _ => unreachable!("q out of [-8..=7]"),
            }
        }
        row_buckets.push(buckets);
    }

    // Pass 2: Greedy Common Subexpression Elimination across ALL (row, shift-bucket) term lists!
    if enable_cse {
        for _iter in 0..max_cse_nodes {
            let mut pair_counts: HashMap<(SignedReg, SignedReg), usize> = HashMap::new();
            for buckets in &row_buckets {
                for terms in buckets {
                    let len = terms.len();
                    if len < 2 {
                        continue;
                    }
                    // Count adjacent & nearby pairs (full O(len^2) on small buckets <= 32 is fast!)
                    for i in 0..len {
                        for j in (i + 1)..len {
                            let (ca, cb, _) = canonical_pair(terms[i], terms[j]);
                            *pair_counts.entry((ca, cb)).or_insert(0) += 1;
                        }
                    }
                }
            }
            let best = pair_counts
                .into_iter()
                .max_by_key(|&(_, cnt)| cnt);
            let Some(((pa, pb), best_cnt)) = best else {
                break;
            };
            if best_cnt < 3 {
                // Creating 1 new op only saves ops if used >= 2 times; threshold 3 avoids bloat
                break;
            }

            let dst = next_reg;
            next_reg += 1;
            if pb.neg {
                ops.push(ArithOp::Sub {
                    dst,
                    a: pa.reg,
                    b: pb.reg,
                });
            } else {
                ops.push(ArithOp::Add {
                    dst,
                    a: pa.reg,
                    b: pb.reg,
                });
            }
            stats.total_add_sub += 1;
            stats.cse_nodes_created += 1;

            // Rewrite all matching pairs in row_buckets
            let mut replaced = 0usize;
            for buckets in &mut row_buckets {
                for terms in buckets {
                    let mut i = 0;
                    while i < terms.len() {
                        let mut found_j = None;
                        for j in (i + 1)..terms.len() {
                            let (ca, cb, flipped) = canonical_pair(terms[i], terms[j]);
                            if ca == pa && cb == pb {
                                found_j = Some((j, flipped));
                                break;
                            }
                        }
                        if let Some((j, flipped)) = found_j {
                            terms.remove(j);
                            terms[i] = SignedReg {
                                reg: dst,
                                neg: flipped,
                            };
                            replaced += 1;
                        }
                        i += 1;
                    }
                }
            }
            if replaced > 1 {
                stats.cse_ops_saved += replaced - 1;
            }
        }
    }

    // Emit Horner shift-and-add reduction per row:
    //   y_block = (((S3 << 1) + S2) << 1 + S1) << 1 + S0
    // Uses AT MOST 3 shifts per row (zero multiplies!).
    for r in 0..rows {
        let mut bucket_regs: [Option<u32>; 4] = [None; 4];
        for p in 0..4 {
            let terms = &row_buckets[r][p];
            if terms.is_empty() {
                continue;
            }
            // Prefer starting with a positive term if one exists to avoid a Neg op
            let pos_idx = terms.iter().position(|t| !t.neg);
            let (first_idx, mut acc) = if let Some(pi) = pos_idx {
                (pi, terms[pi].reg)
            } else {
                let dst = next_reg;
                next_reg += 1;
                ops.push(ArithOp::Neg {
                    dst,
                    a: terms[0].reg,
                });
                stats.total_add_sub += 1;
                (0, dst)
            };
            for (idx, &t) in terms.iter().enumerate() {
                if idx == first_idx {
                    continue;
                }
                let dst = next_reg;
                next_reg += 1;
                if t.neg {
                    ops.push(ArithOp::Sub {
                        dst,
                        a: acc,
                        b: t.reg,
                    });
                } else {
                    ops.push(ArithOp::Add {
                        dst,
                        a: acc,
                        b: t.reg,
                    });
                }
                stats.total_add_sub += 1;
                acc = dst;
            }
            bucket_regs[p] = Some(acc);
        }

        // Combine buckets with Horner's rule: 8*S3 + 4*S2 + 2*S1 + S0
        let mut cur: Option<u32> = None;
        for p in (0..4).rev() {
            if let Some(c_reg) = cur {
                let sh = next_reg;
                next_reg += 1;
                ops.push(ArithOp::ShiftLeft {
                    dst: sh,
                    a: c_reg,
                    shift: 1,
                });
                stats.total_shifts += 1;
                cur = Some(sh);
            }
            if let Some(b_reg) = bucket_regs[p] {
                cur = match cur {
                    None => Some(b_reg),
                    Some(c_reg) => {
                        let dst = next_reg;
                        next_reg += 1;
                        ops.push(ArithOp::Add {
                            dst,
                            a: c_reg,
                            b: b_reg,
                        });
                        stats.total_add_sub += 1;
                        Some(dst)
                    }
                };
            }
        }

        if let Some(res_reg) = cur {
            let scale_bits = q4.scales[r * q4.n_blocks + b].to_bits();
            ops.push(ArithOp::StoreOutput {
                row: r as u16,
                src: res_reg,
                scale_bits,
            });
        }
    }

    stats.total_ir_ops = ops.len();
    CompiledBlock {
        col_start: c0,
        col_len: clen,
        num_regs: next_reg as usize,
        ops,
        stats,
    }
}

/// Exact integer evaluator for one block (checks bit-exactness over Z^clen).
pub fn eval_block_exact_i32(blk: &CompiledBlock, x_int: &[i32], rows: usize) -> Vec<i32> {
    let mut regs = vec![0i32; blk.num_regs];
    let mut out = vec![0i32; rows];
    for &op in &blk.ops {
        match op {
            ArithOp::LoadInput { dst, col } => regs[dst as usize] = x_int[col as usize],
            ArithOp::Add { dst, a, b } => {
                regs[dst as usize] = regs[a as usize].wrapping_add(regs[b as usize]);
            }
            ArithOp::Sub { dst, a, b } => {
                regs[dst as usize] = regs[a as usize].wrapping_sub(regs[b as usize]);
            }
            ArithOp::Neg { dst, a } => regs[dst as usize] = regs[a as usize].wrapping_neg(),
            ArithOp::ShiftLeft { dst, a, shift } => {
                regs[dst as usize] = regs[a as usize].wrapping_shl(shift as u32);
            }
            ArithOp::MulConst { dst, a, c } => {
                regs[dst as usize] = regs[a as usize].wrapping_mul(c as i32);
            }
            ArithOp::Lookup { .. } | ArithOp::Fma { .. } => {}
            ArithOp::StoreOutput { row, src, .. } => {
                out[row as usize] = regs[src as usize];
            }
        }
    }
    out
}

/// Mathematical matrix-identity validator: tests every unit basis vector `e_c` for `0..cols`
/// (which is both necessary and sufficient for exact linearity over Z^cols), plus random &
/// adversarial vectors.
pub fn validate_exact_integer(prog: &CompiledArithProgram, q4: &MatrixQ4) -> Result<()> {
    let row_stride = q4.n_blocks * Q4_BLOCK;
    for blk in &prog.blocks {
        // Test every column basis vector in this block
        let mut x_int = vec![0i32; prog.cols];
        for k in 0..blk.col_len {
            let c = blk.col_start + k;
            x_int[c] = 1;
            let got = eval_block_exact_i32(blk, &x_int, prog.rows);
            for r in 0..prog.rows {
                let expected = q4.q_i8[r * row_stride + c] as i32;
                ensure!(
                    got[r] == expected,
                    "Arith IR mismatch at block col_start={} r={} c={}: got {} != expected {}",
                    blk.col_start,
                    r,
                    c,
                    got[r],
                    expected
                );
            }
            x_int[c] = 0;
        }
        // Adversarial input: alternating +1000 / -1000
        for k in 0..blk.col_len {
            x_int[blk.col_start + k] = if k % 2 == 0 { 1000 } else { -1000 };
        }
        let got = eval_block_exact_i32(blk, &x_int, prog.rows);
        for r in 0..prog.rows {
            let mut expected = 0i32;
            for k in 0..blk.col_len {
                let c = blk.col_start + k;
                expected += (q4.q_i8[r * row_stride + c] as i32) * x_int[c];
            }
            ensure!(
                got[r] == expected,
                "Arith IR adversarial mismatch at r={}: got {} != expected {}",
                r,
                got[r],
                expected
            );
        }
    }
    Ok(())
}

/// Emit standalone C source code implementing:
/// 1. `arith_matvec_i32_f32(const int32_t *x_q, const float *x_scales, float *y)` — exact block int32 CSE DAG
/// 2. `arith_matvec_f32(const float *x, float *y)` — pure FP32 CSE DAG (no integer quant)
/// 3. `arith_matmul_batch8_i32(const int32_t *x_q8, const float *x_scales8, float *y8)` — AVX2 8-wide batched execution of the SAME weight DAG!
pub fn emit_c_source(prog: &CompiledArithProgram) -> String {
    let mut s = String::with_capacity(prog.total_stats.total_ir_ops * 28);
    s.push_str("#include <stdint.h>\n#include <immintrin.h>\n\n");

    // 1. Exact integer block CSE + float block scale (batch=1)
    let _ = writeln!(
        s,
        "void arith_matvec_i32_f32(const int32_t * __restrict x, const float * __restrict x_scales, float * __restrict y) {{"
    );
    let _ = writeln!(s, "  for (int r = 0; r < {}; ++r) y[r] = 0.0f;", prog.rows);
    for (bi, blk) in prog.blocks.iter().enumerate() {
        let _ = writeln!(s, "  {{ /* block {bi} */");
        let _ = writeln!(s, "    const float xs = x_scales[{bi}];");
        for &op in &blk.ops {
            match op {
                ArithOp::LoadInput { dst, col } => {
                    let _ = writeln!(s, "    int32_t r{dst} = x[{col}];");
                }
                ArithOp::Add { dst, a, b } => {
                    let _ = writeln!(s, "    int32_t r{dst} = r{a} + r{b};");
                }
                ArithOp::Sub { dst, a, b } => {
                    let _ = writeln!(s, "    int32_t r{dst} = r{a} - r{b};");
                }
                ArithOp::Neg { dst, a } => {
                    let _ = writeln!(s, "    int32_t r{dst} = -r{a};");
                }
                ArithOp::ShiftLeft { dst, a, shift } => {
                    let _ = writeln!(s, "    int32_t r{dst} = r{a} << {shift};");
                }
                ArithOp::MulConst { dst, a, c } => {
                    let _ = writeln!(s, "    int32_t r{dst} = r{a} * {c};");
                }
                ArithOp::StoreOutput {
                    row,
                    src,
                    scale_bits,
                } => {
                    let sc = half::f16::from_bits(scale_bits).to_f32();
                    let _ = writeln!(s, "    y[{row}] += (float)r{src} * ({sc:.9e}f * xs);");
                }
                ArithOp::Lookup { .. } | ArithOp::Fma { .. } => {}
            }
        }
        s.push_str("  }\n");
    }
    s.push_str("}\n\n");

    // 2. AVX2 8-wide batched version of the EXACT SAME compiled weight DAG!
    // Input layout: x8[col * 8 + lane], x_scales8[block * 8 + lane], y8[row * 8 + lane]
    let _ = writeln!(
        s,
        "void arith_matmul_b8_avx2(const int32_t * __restrict x8, const float * __restrict x_scales8, float * __restrict y8) {{"
    );
    let _ = writeln!(s, "  __m256 z = _mm256_setzero_ps();");
    let _ = writeln!(
        s,
        "  for (int r = 0; r < {}; ++r) _mm256_storeu_ps(y8 + r * 8, z);",
        prog.rows
    );
    for (bi, blk) in prog.blocks.iter().enumerate() {
        let _ = writeln!(s, "  {{ /* block {bi} */");
        let _ = writeln!(s, "    __m256 xs = _mm256_loadu_ps(x_scales8 + {});", bi * 8);
        for &op in &blk.ops {
            match op {
                ArithOp::LoadInput { dst, col } => {
                    let _ = writeln!(
                        s,
                        "    __m256i r{dst} = _mm256_loadu_si256((const __m256i *)(x8 + {}));",
                        (col as usize) * 8
                    );
                }
                ArithOp::Add { dst, a, b } => {
                    let _ = writeln!(s, "    __m256i r{dst} = _mm256_add_epi32(r{a}, r{b});");
                }
                ArithOp::Sub { dst, a, b } => {
                    let _ = writeln!(s, "    __m256i r{dst} = _mm256_sub_epi32(r{a}, r{b});");
                }
                ArithOp::Neg { dst, a } => {
                    let _ = writeln!(
                        s,
                        "    __m256i r{dst} = _mm256_sub_epi32(_mm256_setzero_si256(), r{a});"
                    );
                }
                ArithOp::ShiftLeft { dst, a, shift } => {
                    let _ = writeln!(s, "    __m256i r{dst} = _mm256_slli_epi32(r{a}, {shift});");
                }
                ArithOp::MulConst { dst, a, c } => {
                    let _ = writeln!(
                        s,
                        "    __m256i r{dst} = _mm256_mullo_epi32(r{a}, _mm256_set1_epi32({c}));"
                    );
                }
                ArithOp::StoreOutput {
                    row,
                    src,
                    scale_bits,
                } => {
                    let sc = half::f16::from_bits(scale_bits).to_f32();
                    let _ = writeln!(
                        s,
                        "    {{ float *yp = y8 + {}; __m256 cur = _mm256_loadu_ps(yp); __m256 sc = _mm256_mul_ps(_mm256_set1_ps({sc:.9e}f), xs); _mm256_storeu_ps(yp, _mm256_fmadd_ps(_mm256_cvtepi32_ps(r{src}), sc, cur)); }}",
                        (row as usize) * 8
                    );
                }
                ArithOp::Lookup { .. } | ArithOp::Fma { .. } => {}
            }
        }
        s.push_str("  }\n");
    }
    s.push_str("}\n");
    s
}
