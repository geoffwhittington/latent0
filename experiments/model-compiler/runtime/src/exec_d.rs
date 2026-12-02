//! §8 Experiment D Runtime: Low-Rank Q4, Sparse+Low-Rank, and MoE Base+Delta Execution.

use crate::baselines::{Q4Interleaved, matvec_q4_q8_avx2};
use model_compiler::exp_d_factor::{LowRankQ4, SparsePlusLowRank};

pub struct LowRankRuntime {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub a: Q4Interleaved,
    pub b: Q4Interleaved,
}

impl LowRankRuntime {
    pub fn from_compiled(lr: &LowRankQ4) -> Self {
        Self {
            rows: lr.rows,
            cols: lr.cols,
            rank: lr.rank,
            a: Q4Interleaved::from_q4(&lr.a_q4),
            b: Q4Interleaved::from_q4(&lr.b_q4),
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.a.bytes() + self.b.bytes()
    }

    /// Scratch memory: `rank * 4` bytes.
    pub fn scratch_bytes(&self) -> usize {
        self.rank * 4
    }

    pub fn exec(&self, x: &[f32], y: &mut [f32], multithreaded: bool) {
        let mut h = vec![0.0f32; self.rank];
        matvec_q4_q8_avx2(&self.b, x, &mut h, multithreaded);
        matvec_q4_q8_avx2(&self.a, &h, y, multithreaded);
    }
}

pub struct SparseLowRankRuntime {
    pub lr: LowRankRuntime,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u16>,
    pub vals: Vec<f32>,
    pub serialized_bytes: usize,
}

impl SparseLowRankRuntime {
    pub fn from_compiled(slr: &SparsePlusLowRank) -> Self {
        Self {
            lr: LowRankRuntime::from_compiled(&slr.lr),
            row_ptr: slr.row_ptr.clone(),
            col_idx: slr.col_idx.clone(),
            vals: slr.vals.iter().map(|v| v.to_f32()).collect(),
            serialized_bytes: slr.total_bytes(),
        }
    }

    pub fn exec(&self, x: &[f32], y: &mut [f32], multithreaded: bool) {
        self.lr.exec(x, y, multithreaded);
        for r in 0..self.lr.rows {
            let start = self.row_ptr[r] as usize;
            let end = self.row_ptr[r + 1] as usize;
            let mut s = 0.0f32;
            for k in start..end {
                unsafe {
                    s += *self.vals.get_unchecked(k) * *x.get_unchecked(*self.col_idx.get_unchecked(k) as usize);
                }
            }
            y[r] += s;
        }
    }
}
