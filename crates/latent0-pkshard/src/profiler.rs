//! Phase 5 (§3): Protected Execution Graph Profiler & Machine-Readable Operator Cost Database.
//!
//! Instruments every cryptographic operator (`dpf_embed`, `rmsnorm`, `qkv`, `rope`, `qk_dot`,
//! `softmax_max`, `softmax_exp`, `softmax_recip`, `pv_mul`, `o_proj`, `gu_proj`, `swiglu`,
//! `down_proj`, `lm_head`) with exact measurements of:
//! - Compute latency (`compute_us`), communication wait (`comm_us`), total latency (`total_us`)
//! - Critical-path sequential rounds (`sequential_rounds`) and total message exchanges
//! - Exact serialized wire bytes sent & received (`wire_bytes_sent`, `wire_bytes_recv`)
//! - Offline preprocessing bytes consumed (`preprocess_bytes`)
//! - Working-set allocation estimate (`alloc_bytes`)
//! - Numerical error vs FP64 reference (when measured in operator calibration)

use crate::p2p::MpcPeerChannel;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

/// Aggregated exact execution metrics for a single named operator category.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OperatorCostEntry {
    pub operator: String,
    pub calls: u64,
    pub total_us: u64,
    pub comm_us: u64,
    pub compute_us: u64,
    pub sequential_rounds: u64,
    pub total_exchanges: u64,
    pub wire_bytes_sent: u64,
    pub wire_bytes_recv: u64,
    pub preprocess_bytes: u64,
    pub alloc_bytes_est: u64,
    /// Optional FP64 accuracy metrics (populated during operator accuracy sweeps).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_err_fp64: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_abs_err_fp64: Option<f64>,
}

impl OperatorCostEntry {
    pub fn total_wire_bytes(&self) -> u64 {
        self.wire_bytes_sent + self.wire_bytes_recv
    }
}

/// Complete machine-readable profile of a protected execution run (one token or batch).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutionProfile {
    pub model_name: String,
    pub protocol_version: String,
    pub seq_len: usize,
    pub num_layers: usize,
    pub emulated_rtt_ms: u64,
    pub total_wall_us: u64,
    pub total_comm_us: u64,
    pub total_compute_us: u64,
    pub total_sequential_rounds: u64,
    pub total_wire_bytes_both_dirs: u64,
    pub total_preprocess_bytes: u64,
    pub operators: Vec<OperatorCostEntry>,
}

/// Machine-readable operator cost database (`results/phase5_runs/operator_cost_db.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OperatorCostDb {
    pub generated_at_unix_s: u64,
    pub host_target_abi: String,
    pub profiles: Vec<ExecutionProfile>,
}

/// Live per-operator accumulator attached to a `ProfilingPeerChannel`.
#[derive(Default, Debug)]
pub struct ProfilerState {
    entries: BTreeMap<String, OperatorCostEntry>,
    active_op: String,
    active_start: Option<Instant>,
    active_comm_us: u64,
    active_rounds: u64,
    active_sent: u64,
    active_recv: u64,
}

impl ProfilerState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin_op(&mut self, name: &str) {
        self.active_op = name.to_string();
        self.active_start = Some(Instant::now());
        self.active_comm_us = 0;
        self.active_rounds = 0;
        self.active_sent = 0;
        self.active_recv = 0;
    }

    pub fn end_op(&mut self, preprocess_bytes: u64, alloc_bytes_est: usize) {
        let alloc_bytes_est = alloc_bytes_est as u64;
        let elapsed_us = self
            .active_start
            .take()
            .map(|t| t.elapsed().as_micros() as u64)
            .unwrap_or(0);
        let comm_us = self.active_comm_us.min(elapsed_us);
        let compute_us = elapsed_us.saturating_sub(comm_us);
        let name = if self.active_op.is_empty() {
            "unattributed".to_string()
        } else {
            self.active_op.clone()
        };
        let e = self
            .entries
            .entry(name.clone())
            .or_insert_with(|| OperatorCostEntry {
                operator: name,
                ..Default::default()
            });
        e.calls += 1;
        e.total_us += elapsed_us;
        e.comm_us += comm_us;
        e.compute_us += compute_us;
        e.sequential_rounds += self.active_rounds;
        e.total_exchanges += self.active_rounds;
        e.wire_bytes_sent += self.active_sent;
        e.wire_bytes_recv += self.active_recv;
        e.preprocess_bytes += preprocess_bytes;
        e.alloc_bytes_est = e.alloc_bytes_est.max(alloc_bytes_est);
    }

    pub fn record_exchange(&mut self, elapsed_us: u64, sent: usize, recv: usize) {
        self.active_comm_us += elapsed_us;
        self.active_rounds += 1;
        self.active_sent += sent as u64;
        self.active_recv += recv as u64;
    }

    pub fn finalize(
        &self,
        model_name: impl Into<String>,
        protocol_version: impl Into<String>,
        seq_len: usize,
        num_layers: usize,
        emulated_rtt_ms: u64,
    ) -> ExecutionProfile {
        let mut ops: Vec<OperatorCostEntry> = self.entries.values().cloned().collect();
        // Sort by total wire bytes descending so top bottlenecks are immediately obvious.
        ops.sort_by(|a, b| b.total_wire_bytes().cmp(&a.total_wire_bytes()));
        let total_wall_us = ops.iter().map(|o| o.total_us).sum();
        let total_comm_us = ops.iter().map(|o| o.comm_us).sum();
        let total_compute_us = ops.iter().map(|o| o.compute_us).sum();
        let total_sequential_rounds = ops.iter().map(|o| o.sequential_rounds).sum();
        let total_wire_bytes_both_dirs = ops.iter().map(|o| o.total_wire_bytes()).sum();
        let total_preprocess_bytes = ops.iter().map(|o| o.preprocess_bytes).sum();
        ExecutionProfile {
            model_name: model_name.into(),
            protocol_version: protocol_version.into(),
            seq_len,
            num_layers,
            emulated_rtt_ms,
            total_wall_us,
            total_comm_us,
            total_compute_us,
            total_sequential_rounds,
            total_wire_bytes_both_dirs,
            total_preprocess_bytes,
            operators: ops,
        }
    }
}

/// Transparent wrapper around ANY `MpcPeerChannel` that attributes every exchange round
/// and wire byte to the currently active operator in `ProfilerState`.
pub struct ProfilingPeerChannel<'a> {
    pub inner: &'a mut dyn MpcPeerChannel,
    pub state: ProfilerState,
}

impl<'a> ProfilingPeerChannel<'a> {
    pub fn new(inner: &'a mut dyn MpcPeerChannel) -> Self {
        Self {
            inner,
            state: ProfilerState::new(),
        }
    }

    #[inline]
    pub fn begin_op(&mut self, name: &str) {
        self.state.begin_op(name);
    }

    #[inline]
    pub fn end_op(&mut self, preprocess_bytes: u64, alloc_bytes_est: usize) {
        self.state.end_op(preprocess_bytes, alloc_bytes_est);
    }
}

impl<'a> MpcPeerChannel for ProfilingPeerChannel<'a> {
    fn exchange_u64(&mut self, outgoing: &[u64]) -> Result<Vec<u64>> {
        let t0 = Instant::now();
        let resp = self.inner.exchange_u64(outgoing)?;
        self.state.record_exchange(
            t0.elapsed().as_micros() as u64,
            outgoing.len() * 8,
            resp.len() * 8,
        );
        Ok(resp)
    }

    fn exchange_bytes(&mut self, outgoing: &[u8]) -> Result<Vec<u8>> {
        let t0 = Instant::now();
        let resp = self.inner.exchange_bytes(outgoing)?;
        self.state.record_exchange(
            t0.elapsed().as_micros() as u64,
            outgoing.len(),
            resp.len(),
        );
        Ok(resp)
    }
}
