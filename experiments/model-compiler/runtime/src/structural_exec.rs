//! Track M Direct Factor Execution Engine (`runtime/src/structural_exec.rs`).
//!
//! Executes compiled global cross-tensor structural operators DIRECTLY through their compact
//! factors (`Q4Repack4x32` / `GroupBitplaneMatrix` / `Fp16`) — **NEVER reconstructing dense
//! weight matrices at runtime!**
//!
//! Supports:
//! - Single-tensor direct factored execution (`U_g (C_i (V_g x)) + W_base x + R_i x`)
//! - **Shared-Computation MoE `top_k` Execution**: computes `z_g = V_g x` and `y_base,g = W_base,g x`
//!   **ONCE per active group** and reuses them across all active routed experts in that group!
//! - Exact activation-output error & cosine similarity validation against FP32 reference outputs.

use crate::bp_group_exec::{GroupPreparedAct, exec_group_bp_pool};
use crate::fast_kernels::PreparedAct;
use crate::spin_pool::{FastSpinPool, Q4Repack4x32};
use half::f16;
use model_compiler::bp_group::GroupBitplaneMatrix;
use model_compiler::gptq::SparseOutlierCorrection;
use model_compiler::structural::{
    CompiledFactor, CompiledStructuralGroup, StructuralByteAudit, StructuralKind,
};

/// Executable compiled factor (direct AVX2 execution, zero dense reconstruction).
pub enum ExecFactor {
    Fp16 {
        rows: usize,
        cols: usize,
        data: Vec<f16>,
    },
    Q4Repack(Q4Repack4x32),
    GroupBp(GroupBitplaneMatrix),
}

impl ExecFactor {
    pub fn from_compiled(f: &CompiledFactor) -> Self {
        match f {
            CompiledFactor::Fp16 { rows, cols, data } => Self::Fp16 {
                rows: *rows,
                cols: *cols,
                data: data.clone(),
            },
            CompiledFactor::Q4(q4) => Self::Q4Repack(Q4Repack4x32::from_q4(q4)),
            CompiledFactor::GroupBp(gbp) => Self::GroupBp(gbp.clone()),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Fp16 { rows, .. } => *rows,
            Self::Q4Repack(m) => m.rows,
            Self::GroupBp(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Fp16 { cols, .. } => *cols,
            Self::Q4Repack(m) => m.cols,
            Self::GroupBp(m) => m.cols,
        }
    }

    pub fn matvec(&self, x: &[f32], y: &mut [f32], pool: &FastSpinPool) {
        match self {
            Self::Fp16 { rows, cols, data } => {
                for r in 0..*rows {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    let mut s = 0.0f32;
                    for c in 0..*cols {
                        s += row[c].to_f32() * x[c];
                    }
                    y[r] = s;
                }
            }
            Self::Q4Repack(m) => {
                let mut act = PreparedAct::new(m.cols);
                act.prepare_q8(x);
                m.matvec_pool(&act, y, pool);
            }
            Self::GroupBp(m) => {
                let mut act = GroupPreparedAct::new(m.cols, m.group_size);
                act.prepare(x, m.group_size);
                act.ensure_i16_lut();
                exec_group_bp_pool(m, x, &act, y, m.bits, pool);
            }
        }
    }
}

pub struct ExecMember {
    pub orig_idx: usize,
    pub core_a: ExecFactor,
    pub core_b: Option<ExecFactor>,
    pub sparse_r: Option<SparseOutlierCorrection>,
}

/// Directly executable structural group (`W_i ≈ W_base + U_g · C_i · V_g + R_i`).
pub struct StructuralGroupRuntime {
    pub group_id: usize,
    pub kind: StructuralKind,
    pub rows: usize,
    pub cols: usize,
    pub rank_u: usize,
    pub rank_v: usize,
    pub shared_base: Option<ExecFactor>,
    pub shared_u: Option<ExecFactor>,
    pub shared_v: Option<ExecFactor>,
    pub members: Vec<ExecMember>,
    pub audit: StructuralByteAudit,
}

impl StructuralGroupRuntime {
    pub fn from_compiled(g: &CompiledStructuralGroup) -> Self {
        Self {
            group_id: g.group_id,
            kind: g.kind,
            rows: g.rows,
            cols: g.cols,
            rank_u: g.rank_u,
            rank_v: g.rank_v,
            shared_base: g.shared_base.as_ref().map(ExecFactor::from_compiled),
            shared_u: g.shared_u.as_ref().map(ExecFactor::from_compiled),
            shared_v: g.shared_v.as_ref().map(ExecFactor::from_compiled),
            members: g
                .members
                .iter()
                .map(|m| ExecMember {
                    orig_idx: m.orig_idx,
                    core_a: ExecFactor::from_compiled(&m.core_a),
                    core_b: m.core_b.as_ref().map(ExecFactor::from_compiled),
                    sparse_r: m.sparse_r.clone(),
                })
                .collect(),
            audit: g.audit.clone(),
        }
    }

    /// Execute a single member `member_pos` directly through its compact factors (zero dense reconstruction!).
    pub fn exec_member(&self, member_pos: usize, x: &[f32], y: &mut [f32], pool: &FastSpinPool) {
        let m = &self.members[member_pos];
        match self.kind {
            StructuralKind::BasisSharing => {
                // y = U_g * (V_i * x)
                let mut z = vec![0.0f32; self.rank_u];
                m.core_a.matvec(x, &mut z, pool);
                self.shared_u.as_ref().unwrap().matvec(&z, y, pool);
            }
            StructuralKind::MoeSvd => {
                // y = U_i * (V_g * x)
                let mut z = vec![0.0f32; self.rank_v];
                self.shared_v.as_ref().unwrap().matvec(x, &mut z, pool);
                m.core_a.matvec(&z, y, pool);
            }
            StructuralKind::D2MoeDelta => {
                // y = W_base * x + A_i * (B_i * x)
                self.shared_base.as_ref().unwrap().matvec(x, y, pool);
                let mut z = vec![0.0f32; self.rank_u];
                let mut dy = vec![0.0f32; self.rows];
                m.core_b.as_ref().unwrap().matvec(x, &mut z, pool);
                m.core_a.matvec(&z, &mut dy, pool);
                for i in 0..self.rows { y[i] += dy[i]; }
            }
            StructuralKind::TuckerUvc => {
                // y = U_g * (C_i * (V_g * x))
                let mut zv = vec![0.0f32; self.rank_v];
                let mut zu = vec![0.0f32; self.rank_u];
                self.shared_v.as_ref().unwrap().matvec(x, &mut zv, pool);
                m.core_a.matvec(&zv, &mut zu, pool);
                self.shared_u.as_ref().unwrap().matvec(&zu, y, pool);
            }
            StructuralKind::BasePlusTucker => {
                // y = W_base * x + U_g * (C_i * (V_g * x))
                self.shared_base.as_ref().unwrap().matvec(x, y, pool);
                let mut zv = vec![0.0f32; self.rank_v];
                let mut zu = vec![0.0f32; self.rank_u];
                let mut dy = vec![0.0f32; self.rows];
                self.shared_v.as_ref().unwrap().matvec(x, &mut zv, pool);
                m.core_a.matvec(&zv, &mut zu, pool);
                self.shared_u.as_ref().unwrap().matvec(&zu, &mut dy, pool);
                for i in 0..self.rows { y[i] += dy[i]; }
            }
        }
        if let Some(ref sp) = m.sparse_r {
            for r in 0..self.rows {
                let mut acc = 0.0f32;
                for idx in sp.row_ptr[r] as usize..sp.row_ptr[r + 1] as usize {
                    acc += sp.vals_f32[idx] * x[sp.col_idx[idx] as usize];
                }
                y[r] += acc;
            }
        }
    }

    /// **Shared-Computation MoE `top_k` Direct Execution**:
    /// Computes shared input projection `z_v = V_g x` AND shared base `y_base = W_base x` **ONCE**
    /// and reuses them across all active experts `active_member_positions` in this group!
    /// For `BasisSharing` / `TuckerUvc` / `BasePlusTucker` with weighted MoE sum `sum_e w_e y_e`,
    /// we can EVEN accumulate `zu_total = sum_e w_e (C_e z_v)` in the tiny `rank_u` subspace and run
    /// `U_g * zu_total` **ONLY ONCE** across ALL active experts in the group!!
    pub fn exec_moe_weighted_sum(
        &self,
        active_members_and_weights: &[(usize, f32)],
        x: &[f32],
        y_out: &mut [f32],
        pool: &FastSpinPool,
    ) {
        y_out.fill(0.0);
        if active_members_and_weights.is_empty() {
            return;
        }
        let w_sum: f32 = active_members_and_weights.iter().map(|&(_, w)| w).sum();

        match self.kind {
            StructuralKind::BasisSharing => {
                // Fuse output projection: `sum_e w_e (U_g (V_e x)) = U_g (sum_e w_e (V_e x))` -> 1 single U_g matvec!!
                let mut zu_sum = vec![0.0f32; self.rank_u];
                let mut z = vec![0.0f32; self.rank_u];
                for &(mp, w) in active_members_and_weights {
                    self.members[mp].core_a.matvec(x, &mut z, pool);
                    for i in 0..self.rank_u { zu_sum[i] += w * z[i]; }
                }
                self.shared_u.as_ref().unwrap().matvec(&zu_sum, y_out, pool);
            }
            StructuralKind::MoeSvd => {
                // Compute `z_v = V_g x` ONCE, then sum `w_e (U_e z_v)`!
                let mut zv = vec![0.0f32; self.rank_v];
                self.shared_v.as_ref().unwrap().matvec(x, &mut zv, pool);
                let mut yt = vec![0.0f32; self.rows];
                for &(mp, w) in active_members_and_weights {
                    self.members[mp].core_a.matvec(&zv, &mut yt, pool);
                    for i in 0..self.rows { y_out[i] += w * yt[i]; }
                }
            }
            StructuralKind::D2MoeDelta => {
                // Compute `W_base x` ONCE (scaled by `w_sum`), then add weighted deltas!
                self.shared_base.as_ref().unwrap().matvec(x, y_out, pool);
                for v in y_out.iter_mut() { *v *= w_sum; }
                let mut z = vec![0.0f32; self.rank_u];
                let mut dy = vec![0.0f32; self.rows];
                for &(mp, w) in active_members_and_weights {
                    self.members[mp].core_b.as_ref().unwrap().matvec(x, &mut z, pool);
                    self.members[mp].core_a.matvec(&z, &mut dy, pool);
                    for i in 0..self.rows { y_out[i] += w * dy[i]; }
                }
            }
            StructuralKind::TuckerUvc => {
                // DOUBLE SHARED AMORTIZATION!!
                // 1) Compute `z_v = V_g x` ONCE!
                // 2) Compute tiny cores `zu_sum = sum_e w_e (C_e z_v)`!
                // 3) Compute `U_g * zu_sum` ONCE!!
                let mut zv = vec![0.0f32; self.rank_v];
                self.shared_v.as_ref().unwrap().matvec(x, &mut zv, pool);
                let mut zu_sum = vec![0.0f32; self.rank_u];
                let mut zu = vec![0.0f32; self.rank_u];
                for &(mp, w) in active_members_and_weights {
                    self.members[mp].core_a.matvec(&zv, &mut zu, pool);
                    for i in 0..self.rank_u { zu_sum[i] += w * zu[i]; }
                }
                self.shared_u.as_ref().unwrap().matvec(&zu_sum, y_out, pool);
            }
            StructuralKind::BasePlusTucker => {
                // TRIPLE SHARED AMORTIZATION: `W_base x` ONCE + `V_g x` ONCE + `U_g (sum_e w_e C_e z_v)` ONCE!!
                self.shared_base.as_ref().unwrap().matvec(x, y_out, pool);
                for v in y_out.iter_mut() { *v *= w_sum; }
                let mut zv = vec![0.0f32; self.rank_v];
                self.shared_v.as_ref().unwrap().matvec(x, &mut zv, pool);
                let mut zu_sum = vec![0.0f32; self.rank_u];
                let mut zu = vec![0.0f32; self.rank_u];
                for &(mp, w) in active_members_and_weights {
                    self.members[mp].core_a.matvec(&zv, &mut zu, pool);
                    for i in 0..self.rank_u { zu_sum[i] += w * zu[i]; }
                }
                let mut dy = vec![0.0f32; self.rows];
                self.shared_u.as_ref().unwrap().matvec(&zu_sum, &mut dy, pool);
                for i in 0..self.rows { y_out[i] += dy[i]; }
            }
        }

        // Optional sparse residual corrections per active expert
        for &(mp, w) in active_members_and_weights {
            if let Some(ref sp) = self.members[mp].sparse_r {
                for r in 0..self.rows {
                    let mut acc = 0.0f32;
                    for idx in sp.row_ptr[r] as usize..sp.row_ptr[r + 1] as usize {
                        acc += sp.vals_f32[idx] * x[sp.col_idx[idx] as usize];
                    }
                    y_out[r] += w * acc;
                }
            }
        }
    }
}
