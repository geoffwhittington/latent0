//! Versioned Control-Plane `ExecutionPath`, Trust-Domain Independence, Rolling Reservations,
//! and Signed Receipt types for Latent0 Phase 4 Public-Key-Bound Distributed Inference.
//!
//! Strictly control-plane metadata ONLY: this module NEVER carries prompts, tokens,
//! activations, secret shares, KV-cache contents, private keys, or inference outputs.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const EXECUTION_PATH_VERSION: u16 = 1;

/// Administrative & infrastructure trust-domain identity of a worker.
/// Independent MPC lanes MUST NEVER share an operator, organization, or administrative domain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustDomain {
    /// Primary operator identifier (e.g. `"op:alpha"`).
    pub operator_domain: String,
    /// Organization / legal entity identifier (e.g. `"org:acme-a"`).
    pub org_id: String,
    /// Infrastructure / administrative control boundary (e.g. `"infra:dc-east-1"`).
    #[serde(default)]
    pub admin_domain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
}

impl TrustDomain {
    pub fn new(operator_domain: impl Into<String>, org_id: impl Into<String>, admin_domain: impl Into<String>) -> Self {
        Self {
            operator_domain: operator_domain.into(),
            org_id: org_id.into(),
            admin_domain: admin_domain.into(),
            region: None,
        }
    }

    /// Two trust domains collide if ANY non-empty ownership/org/admin identifier matches.
    pub fn conflicts_with(&self, other: &TrustDomain) -> bool {
        if !self.operator_domain.is_empty() && self.operator_domain == other.operator_domain {
            return true;
        }
        if !self.org_id.is_empty() && self.org_id == other.org_id {
            return true;
        }
        if !self.admin_domain.is_empty() && self.admin_domain == other.admin_domain {
            return true;
        }
        false
    }
}

/// Content-addressed compiled model shard advertised by a worker or registry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardArtifactRef {
    /// Content-addressed digest (`"sha256:<hex>"`).
    pub artifact_id: String,
    pub model_id: String,
    pub shard_index: u32,
    pub total_shards: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub target_abi: String,
    pub quant_format: String,
    pub size_bytes: u64,
    pub resident_in_ram: bool,
}

/// Per-GPU accelerator capability advertisement reported by a worker to the control plane (Phase 14).
/// Strictly metadata ONLY — carries zero user data, prompts, or activations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuCapabilityAdvertisement {
    pub device_name: String,
    /// `"nvidia-cuda"` | `"amd-rocm-hip"` | `"apple-metal"` | `"vulkan-compute"` | `"webgpu-wgsl"` | `"cpu-simd-exact"`
    pub backend: String,
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    /// Measured exact `Z_{2^64}` secret-share linear throughput (GOPS).
    #[serde(default)]
    pub measured_z64_gops: f64,
    /// Measured negacyclic NTT (`N=8192`) ops/sec.
    #[serde(default)]
    pub measured_ntt_ops_per_s: f64,
    /// Supported cryptographic execution backends (e.g. `["compact_mpc_v10", "rss3p", "ckks_n8192", "fss_dcf"]`).
    #[serde(default)]
    pub supported_crypto_backends: Vec<String>,
    #[serde(default)]
    pub supports_gpu_resident_kv: bool,
    #[serde(default)]
    pub supports_async_overlap: bool,
    /// `"implemented"` | `"compiled"` | `"functionally_tested"` | `"hardware_performance_validated"`
    #[serde(default)]
    pub validation_status: String,
}

/// Optional accelerator preference attached to `PlanPathRequest` (Phase 14).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorPreference {
    /// Minimum free VRAM per shard in MiB (e.g., 4096 for 4 GB consumer GPUs).
    #[serde(default)]
    pub min_vram_free_mb: u64,
    /// Optional required cryptographic backend (e.g. `"compact_mpc_v10"`, `"ckks_n8192"`).
    #[serde(default)]
    pub required_crypto_backend: Option<String>,
    /// Allow heterogeneous backends across MPC lanes (e.g., NVIDIA Lane 0 + AMD/Metal/CPU Lane 1).
    #[serde(default = "default_true_pref")]
    pub allow_heterogeneous_lanes: bool,
    /// Allow CPU fallback if no GPU matches VRAM/backend constraints.
    #[serde(default = "default_true_pref")]
    pub allow_cpu_fallback: bool,
}

fn default_true_pref() -> bool {
    true
}

/// Worker control-plane registration for Phase 4 direct P2P compiled shard execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct P2pWorkerDescriptor {
    pub worker_id: String,
    pub trust_domain: TrustDomain,
    /// Worker Ed25519 verifying key (hex, 32 bytes) for receipts and identity.
    pub ed25519_pk_hex: String,
    /// Worker static X25519 HPKE public key (hex, 32 bytes) for direct `L0HOP002` sealing.
    pub x25519_pk_hex: String,
    /// Direct TCP endpoint (`host:port`) reachable by API and peer workers (no coordinator relay!).
    pub p2p_endpoint: String,
    pub target_abi: String,
    pub max_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub max_sessions: u32,
    pub active_sessions: u32,
    pub pool_ids: Vec<String>,
    pub public_opted_in: bool,
    pub artifacts: Vec<ShardArtifactRef>,
    /// Phase 14 advertised GPU/accelerator devices on this worker (optional; empty = CPU-only).
    #[serde(default)]
    pub gpu_capabilities: Vec<GpuCapabilityAdvertisement>,
    #[serde(default)]
    pub rtt_ms_estimate: f64,
    #[serde(default)]
    pub healthy: bool,
    #[serde(default)]
    pub last_heartbeat_unix_ms: u64,
}

/// One assigned shard stage in a lane of an `ExecutionPath`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAssignment {
    pub stage_index: u16,
    pub party_id: u8,
    pub worker_id: String,
    pub trust_domain: TrustDomain,
    pub worker_ed25519_pk_hex: String,
    pub worker_x25519_pk_hex: String,
    pub p2p_endpoint: String,
    pub artifact_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
    /// `"api"` for stage 0, otherwise predecessor `worker_id`.
    pub permitted_predecessor: String,
    /// `"api"` for terminal stage, otherwise successor `worker_id`.
    pub permitted_successor: String,
    /// Authorized cross-lane MPC peer worker ID at the same stage.
    pub peer_mpc_worker_id: String,
    pub peer_mpc_endpoint: String,
    pub peer_mpc_x25519_pk_hex: String,
    /// Eligible warm standby worker IDs (already vetted for trust-domain independence).
    pub standby_worker_ids: Vec<String>,
}

/// One complete MPC share lane (`API -> stage 0 -> ... -> stage S-1 -> API`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneAssignment {
    pub party_id: u8,
    pub stages: Vec<StageAssignment>,
}

/// Pre-authorized, coordinator-signed complete execution route for an inference session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPath {
    pub version: u16,
    pub path_id: String,
    pub session_id: String,
    pub model_id: String,
    pub model_version: String,
    pub privacy_mode: String,
    pub route_epoch: u64,
    /// Trusted API gateway X25519 public key (hex, 32 bytes) for terminal `L0RESP02` sealing.
    pub api_recipient_x25519_pk_hex: String,
    /// Direct TCP endpoint where terminal workers deliver `L0RESP02` (or `"inline-reply"`).
    pub api_recipient_endpoint: String,
    pub pool_id: String,
    pub context_budget: u32,
    pub generation_budget: u32,
    /// Rolling token window currently authorized `[window_start_pos, window_end_pos)`.
    pub window_tokens: u32,
    pub window_start_pos: u32,
    pub window_end_pos: u32,
    pub speculative_batch_limit: u16,
    pub issued_at_unix_ms: u64,
    pub expires_at_unix_ms: u64,
    pub estimated_credits: u64,
    pub lanes: Vec<LaneAssignment>,
    /// Coordinator Ed25519 public key (hex, 32 bytes).
    pub coordinator_ed25519_pk_hex: String,
    /// Ed25519 signature (hex, 64 bytes) over `canonical_signing_bytes()`.
    pub coordinator_signature_hex: String,
}

impl ExecutionPath {
    /// Deterministic SHA-256 digest of all immutable route fields (excluding `coordinator_signature_hex`).
    pub fn canonical_signing_digest(&self) -> [u8; 32] {
        let mut unsigned = self.clone();
        unsigned.coordinator_signature_hex.clear();
        let bytes = serde_json::to_vec(&unsigned).expect("ExecutionPath serialization is infallible");
        let mut h = Sha256::new();
        h.update(b"latent0:execution_path:v1:");
        h.update(&bytes);
        h.finalize().into()
    }

    /// Verify strict cross-lane trust-domain independence across all stages of Lane 0 vs Lane 1.
    /// In Phase 15 `single_worker_fhe_v1` mode, a single untrusted worker executes under RNS-CKKS
    /// with ONLY public evaluation keys — eliminating BOTH independent-operator-pair and metro constraints!
    pub fn verify_lane_independence(&self) -> Result<(), String> {
        if self.privacy_mode == "single_worker_fhe_v1" {
            if self.lanes.len() != 1 || self.lanes[0].stages.is_empty() {
                return Err("single_worker_fhe_v1 ExecutionPath requires exactly 1 non-empty lane".into());
            }
            return Ok(());
        }
        if self.lanes.len() < 2 {
            return Err("ExecutionPath requires at least 2 MPC lanes".into());
        }
        for i in 0..self.lanes.len() {
            for j in (i + 1)..self.lanes.len() {
                for sa in &self.lanes[i].stages {
                    for sb in &self.lanes[j].stages {
                        if sa.worker_id == sb.worker_id {
                            return Err(format!(
                                "worker {} assigned to both lane {} and lane {}",
                                sa.worker_id, self.lanes[i].party_id, self.lanes[j].party_id
                            ));
                        }
                        if sa.trust_domain.conflicts_with(&sb.trust_domain) {
                            return Err(format!(
                                "trust-domain conflict between lane {} worker {} ({:?}) and lane {} worker {} ({:?})",
                                self.lanes[i].party_id,
                                sa.worker_id,
                                sa.trust_domain,
                                self.lanes[j].party_id,
                                sb.worker_id,
                                sb.trust_domain
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn stage_for(&self, party_id: u8, stage_index: u16) -> Option<&StageAssignment> {
        self.lanes
            .iter()
            .find(|l| l.party_id == party_id)?
            .stages
            .iter()
            .find(|s| s.stage_index == stage_index)
    }
}

/// Request from API to Coordinator to plan & reserve an `ExecutionPath`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanPathRequest {
    pub session_id: String,
    pub model_id: String,
    pub pool_id: String,
    pub context_budget: u32,
    pub generation_budget: u32,
    pub window_tokens: u32,
    #[serde(default = "default_privacy_mode")]
    pub privacy_mode: String,
    pub api_recipient_x25519_pk_hex: String,
    pub api_recipient_endpoint: String,
    #[serde(default = "default_spec_batch")]
    pub speculative_batch_limit: u16,
    #[serde(default)]
    pub max_credits: Option<u64>,
    #[serde(default)]
    pub preferred_shards: Option<u32>,
    #[serde(default)]
    pub accelerator_preference: Option<AcceleratorPreference>,
}

fn default_privacy_mode() -> String {
    "pk_sealed_mpc2p_v1".into()
}

fn default_spec_batch() -> u16 {
    4
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanPathResponse {
    pub path: ExecutionPath,
    pub warm_artifacts_used: usize,
    pub cold_artifacts_needed: usize,
    pub reserved_worker_count: usize,
}

/// Asynchronous rolling token-window renewal request (sent before current window expires).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenewWindowRequest {
    pub path_id: String,
    pub session_id: String,
    pub current_epoch: u64,
    pub add_tokens: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenewWindowResponse {
    pub path: ExecutionPath,
}

/// Failure report & standby replica failover request (bumps `route_epoch` and preserves trust-domain history).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FailoverRequest {
    pub path_id: String,
    pub session_id: String,
    pub failed_party_id: u8,
    pub failed_stage_index: u16,
    pub failed_worker_id: String,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FailoverResponse {
    pub path: ExecutionPath,
    pub replacement_worker_id: String,
    pub new_epoch: u64,
}

/// Ed25519-signed execution receipt emitted by a worker (accountability, NOT a mathematical proof).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedShardReceipt {
    pub session_id: String,
    pub path_id: String,
    pub route_epoch: u64,
    pub party_id: u8,
    pub stage_index: u16,
    pub worker_id: String,
    pub artifact_id: String,
    pub token_pos: u32,
    pub sequence_no: u64,
    pub input_digest_hex: String,
    pub output_digest_hex: String,
    pub prev_receipt_hash_hex: String,
    pub exec_us: u64,
    pub worker_ed25519_pk_hex: String,
    pub signature_hex: String,
}

impl SignedShardReceipt {
    pub fn canonical_signing_digest(&self) -> [u8; 32] {
        let mut unsigned = self.clone();
        unsigned.signature_hex.clear();
        let bytes = serde_json::to_vec(&unsigned).expect("receipt json infallible");
        let mut h = Sha256::new();
        h.update(b"latent0:shard_receipt:v1:");
        h.update(&bytes);
        h.finalize().into()
    }
}

/// Control-plane telemetry snapshot (strictly zero private payload exposure).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ControlPlaneStats {
    pub registered_workers: usize,
    pub healthy_workers: usize,
    pub active_paths: usize,
    pub total_paths_planned: u64,
    pub total_window_renewals: u64,
    pub total_failovers: u64,
    pub total_receipts_recorded: u64,
    /// MUST ALWAYS BE 0 in Phase 4 P2P mode!
    pub inference_payload_bytes_relayed: u64,
    pub control_plane_requests_total: u64,
    pub credits_reserved_total: u64,
    pub credits_settled_total: u64,
}

// =========================================================================
// Phase 6 (§13): Generalized Multimodal Execution Units & Coordinator Permits
// =========================================================================

/// Generalized execution unit across all Latent0 platform workloads (§13).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadExecutionUnit {
    TextToken,
    PrefillBlock,
    ImagePatchBlock,
    DenoisingStep,
    VideoLatentBlock,
    AudioFrameBlock,
    DecisionEvaluation,
    EmbeddingBatch,
}

/// Bounds enforced by coordinator-signed generalized execution permits (§13).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaResourceLimits {
    pub max_steps: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub max_frames: u32,
    pub max_audio_seconds: u32,
    pub max_state_bytes: u64,
}

impl Default for MediaResourceLimits {
    fn default() -> Self {
        Self {
            max_steps: 512,
            max_width: 1024,
            max_height: 1024,
            max_frames: 32,
            max_audio_seconds: 60,
            max_state_bytes: 256 << 20,
        }
    }
}

/// Coordinator-signed generalized execution permit governing arbitrary DAG workloads
/// (text, VLM, embeddings, diffusion denoising loops, ASR/TTS/audio, video, Laya decisions).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneralizedExecutionPermit {
    pub permit_id: String,
    pub session_id: String,
    pub model_id: String,
    pub security_mode: String, // "native_local" | "private_pool" | "pk_sealed_mpc2p"
    pub unit_kind: WorkloadExecutionUnit,
    pub allowed_units_start: u32,
    pub allowed_units_end: u32,
    pub allowed_stage_transitions: Vec<(u16, u16)>,
    pub limits: MediaResourceLimits,
    pub expires_unix_ms: u64,
    pub coordinator_sig_hex: String,
}

impl GeneralizedExecutionPermit {
    pub fn canonical_signing_digest(&self) -> [u8; 32] {
        let mut unsigned = self.clone();
        unsigned.coordinator_sig_hex.clear();
        let bytes = serde_json::to_vec(&unsigned).expect("permit json infallible");
        let mut h = Sha256::new();
        h.update(b"latent0:generalized_permit:v1:");
        h.update(&bytes);
        h.finalize().into()
    }

    /// Enforce step window, transition authorization, and resource bounds locally on worker!
    pub fn authorize_step(
        &self,
        unit_index: u32,
        from_stage: u16,
        to_stage: u16,
        width: u32,
        height: u32,
        frames: u32,
        now_unix_ms: u64,
    ) -> Result<(), String> {
        if now_unix_ms > self.expires_unix_ms {
            return Err("generalized execution permit expired".into());
        }
        if unit_index < self.allowed_units_start || unit_index >= self.allowed_units_end {
            return Err(format!(
                "unit {unit_index} outside permitted window [{}..{})",
                self.allowed_units_start, self.allowed_units_end
            ));
        }
        if from_stage != to_stage
            && !self
                .allowed_stage_transitions
                .contains(&(from_stage, to_stage))
        {
            return Err(format!(
                "unauthorized stage transition {from_stage} -> {to_stage}"
            ));
        }
        if width > self.limits.max_width || height > self.limits.max_height {
            return Err(format!(
                "resolution {width}x{height} exceeds permit limit {}x{}",
                self.limits.max_width, self.limits.max_height
            ));
        }
        if frames > self.limits.max_frames {
            return Err(format!(
                "frames {frames} exceeds permit limit {}",
                self.limits.max_frames
            ));
        }
        Ok(())
    }
}
