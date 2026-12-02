//! Phase 6 (§12, §31): Universal Signed Compiled Model Artifact Format v3 (`L0ART003`).
//!
//! Binary layout:
//! ```text
//! [magic: 8B = "L0ART003"]
//! [header_len: u32 LE]
//! [header_json: canonical JSON UniversalArtifactHeader]
//! [payload_len: u64 LE]
//! [payload_bytes: compiled quantized/factored weights + spline tables]
//! [payload_sha256: 32B]
//! [ed25519_sig: 64B over SHA-256(magic || header_len || header_json || payload_sha256)]
//! ```
//!
//! Carries: model family, modalities, tasks, full `ExecutionGraph` IR, supported hardware targets,
//! supported security modes, persistent state layout, preprocessing requirements, source license,
//! and progressive family links (base/draft/full shared storage!).

use crate::ir::{ExecutionGraph, Modality, SecurityMode, TaskKind};
use anyhow::{Context, Result, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const MAGIC_ARTIFACT_V3: &[u8; 8] = b"L0ART003";

/// Hardware compilation target descriptor (§31).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareTargetSpec {
    pub target_id: String, // e.g. "x86_64-linux-avx2", "x86_64-linux-avx512", "aarch64-linux-neon", "apple-metal", "nvidia-cuda", "amd-rocm", "vulkan-compute", "webgpu-wgsl"
    pub backend_kind: String, // "cpu_simd" | "metal" | "cuda" | "rocm" | "vulkan" | "webgpu"
    pub kernel_format: String, // "q8_row_z64" | "q4_g64_z64" | "fp16_tensor" | "bf16_tensor"
    pub verified_on_host: bool,
}

impl HardwareTargetSpec {
    /// Phase 14: Build a signed artifact hardware target entry from a compiler-generated `HardwareExecutionPlan`.
    pub fn from_phase14_plan(plan: &latent0_gpu::phase14_planner::HardwareExecutionPlan) -> Self {
        let backend_kind = match plan.backend {
            latent0_gpu::phase14_accel::AccelBackendKind::NvidiaCuda => "cuda",
            latent0_gpu::phase14_accel::AccelBackendKind::AmdRocmHip => "rocm",
            latent0_gpu::phase14_accel::AccelBackendKind::AppleMetal => "metal",
            latent0_gpu::phase14_accel::AccelBackendKind::VulkanCompute => "vulkan",
            latent0_gpu::phase14_accel::AccelBackendKind::WebGpu => "webgpu",
            latent0_gpu::phase14_accel::AccelBackendKind::CpuSimd => "cpu_simd",
        };
        Self {
            target_id: plan.backend.as_target_id().into(),
            backend_kind: backend_kind.into(),
            kernel_format: format!("{}:shards={}:vram={}MB", plan.memory_layout, plan.recommended_shards, plan.total_vram_per_shard_mb.ceil() as u64),
            verified_on_host: matches!(
                plan.backend,
                latent0_gpu::phase14_accel::AccelBackendKind::VulkanCompute
                    | latent0_gpu::phase14_accel::AccelBackendKind::WebGpu
                    | latent0_gpu::phase14_accel::AccelBackendKind::CpuSimd
            ),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorBlobEntry {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreprocessingSpec {
    pub required_for_modes: Vec<SecurityMode>,
    pub offline_bytes_per_unit_est: u64,
    pub consumes_one_time_masks: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProgressiveFamilyMeta {
    pub family_id: String,
    pub tier: String, // "base" | "draft" | "full" | "residual_refinement"
    pub parent_artifact_id: Option<String>,
    pub shared_weight_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UniversalArtifactHeader {
    pub format_version: u32,
    pub artifact_id: String,
    pub model_id: String,
    pub model_family: String,
    pub source_license: String,
    pub modalities_in: Vec<Modality>,
    pub modalities_out: Vec<Modality>,
    pub tasks: Vec<TaskKind>,
    pub stage_index: u16,
    pub total_stages: u16,
    pub supported_security_modes: Vec<SecurityMode>,
    pub hardware_targets: Vec<HardwareTargetSpec>,
    pub preprocessing: PreprocessingSpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progressive_family: Option<ProgressiveFamilyMeta>,
    pub execution_graph: ExecutionGraph,
    pub tensors: Vec<TensorBlobEntry>,
    pub publisher_ed25519_pk_hex: String,
}

#[derive(Clone, Debug)]
pub struct UniversalArtifactV3 {
    pub header: UniversalArtifactHeader,
    pub payload: Vec<u8>,
    pub payload_sha256: [u8; 32],
    pub signature: [u8; 64],
}

impl UniversalArtifactV3 {
    fn signing_digest(header_bytes: &[u8], payload_sha256: &[u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(MAGIC_ARTIFACT_V3);
        h.update((header_bytes.len() as u32).to_le_bytes());
        h.update(header_bytes);
        h.update(payload_sha256);
        h.finalize().into()
    }

    /// Sign and assemble a verified `L0ART003` artifact.
    pub fn build_signed(
        mut header: UniversalArtifactHeader,
        payload: Vec<u8>,
        signing_key: &SigningKey,
    ) -> Result<Self> {
        header.execution_graph.validate(SecurityMode::NativeLocal)?;
        header.publisher_ed25519_pk_hex = hex_encode(signing_key.verifying_key().as_bytes());
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let header_bytes = serde_json::to_vec(&header)?;
        let digest = Self::signing_digest(&header_bytes, &payload_sha256);
        let sig = signing_key.sign(&digest).to_bytes();
        Ok(Self {
            header,
            payload,
            payload_sha256,
            signature: sig,
        })
    }

    pub fn save(&self, path: &Path) -> Result<u64> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let header_bytes = serde_json::to_vec(&self.header)?;
        let mut out = Vec::with_capacity(8 + 4 + header_bytes.len() + 8 + self.payload.len() + 32 + 64);
        out.extend_from_slice(MAGIC_ARTIFACT_V3);
        out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&(self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.payload);
        out.extend_from_slice(&self.payload_sha256);
        out.extend_from_slice(&self.signature);
        std::fs::write(path, &out).with_context(|| format!("writing {}", path.display()))?;
        Ok(out.len() as u64)
    }

    pub fn load_verified(path: &Path, trusted_pk: Option<&[u8; 32]>) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(data.len() >= 8 + 4 + 8 + 32 + 64, "L0ART003 artifact truncated");
        ensure!(&data[0..8] == MAGIC_ARTIFACT_V3, "bad L0ART003 magic");
        let hlen = u32::from_le_bytes(data[8..12].try_into()?) as usize;
        let h_end = 12 + hlen;
        ensure!(h_end + 8 + 32 + 64 <= data.len(), "L0ART003 header length overflow");
        let header_bytes = &data[12..h_end];
        let plen = u64::from_le_bytes(data[h_end..h_end + 8].try_into()?) as usize;
        let p_start = h_end + 8;
        let p_end = p_start + plen;
        ensure!(p_end + 96 == data.len(), "L0ART003 payload length mismatch");

        let payload = data[p_start..p_end].to_vec();
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&data[p_end..p_end + 32]);
        let actual_sha: [u8; 32] = Sha256::digest(&payload).into();
        ensure!(actual_sha == payload_sha256, "L0ART003 payload SHA-256 mismatch (tampered!)");

        let mut sig_bytes = [0u8; 64];
        sig_bytes.copy_from_slice(&data[p_end + 32..p_end + 96]);
        let header: UniversalArtifactHeader = serde_json::from_slice(header_bytes)?;
        let pk_bytes = hex_decode_32(&header.publisher_ed25519_pk_hex)?;
        if let Some(tpk) = trusted_pk {
            ensure!(&pk_bytes == tpk, "L0ART003 publisher public key mismatch");
        }
        let vk = VerifyingKey::from_bytes(&pk_bytes)?;
        let digest = Self::signing_digest(header_bytes, &payload_sha256);
        let sig = Signature::from_bytes(&sig_bytes);
        vk.verify(&digest, &sig).context("L0ART003 Ed25519 signature verification failed")?;

        Ok(Self {
            header,
            payload,
            payload_sha256,
            signature: sig_bytes,
        })
    }

    pub fn tensor_slice(&self, name: &str) -> Result<&[u8]> {
        let entry = self
            .header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found in artifact"))?;
        let s = entry.offset as usize;
        let e = s + entry.length as usize;
        ensure!(e <= self.payload.len(), "tensor '{name}' out of bounds");
        Ok(&self.payload[s..e])
    }
}

pub fn hex_encode(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn hex_decode_32(s: &str) -> Result<[u8; 32]> {
    ensure!(s.len() == 64, "expected 64 hex chars, got {}", s.len());
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l0art003_sign_verify_and_reject_tamper() {
        let sk = SigningKey::from_bytes(&[0x33u8; 32]);
        let graph = ExecutionGraph::build_image_diffusion("segmind/tiny-sd", 4, 256, 256);
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: "art-tiny-sd-stage0".into(),
            model_id: "segmind/tiny-sd".into(),
            model_family: "stable_diffusion".into(),
            source_license: "creativeml-openrail-m".into(),
            modalities_in: graph.modalities_in.clone(),
            modalities_out: graph.modalities_out.clone(),
            tasks: graph.tasks.clone(),
            stage_index: 0,
            total_stages: 3,
            supported_security_modes: graph.supported_security_modes(),
            hardware_targets: vec![HardwareTargetSpec {
                target_id: "x86_64-linux-avx2".into(),
                backend_kind: "cpu_simd".into(),
                kernel_format: "fp32_native".into(),
                verified_on_host: true,
            }],
            preprocessing: PreprocessingSpec {
                required_for_modes: vec![],
                offline_bytes_per_unit_est: 0,
                consumes_one_time_masks: false,
            },
            progressive_family: None,
            execution_graph: graph,
            tensors: vec![TensorBlobEntry {
                name: "dummy".into(),
                offset: 0,
                length: 16,
                dtype: "f32".into(),
                shape: vec![4],
            }],
            publisher_ed25519_pk_hex: String::new(),
        };
        let art = UniversalArtifactV3::build_signed(hdr, vec![0xab; 16], &sk).unwrap();
        let tmp = std::env::temp_dir().join("test_l0art003.bin");
        art.save(&tmp).unwrap();
        let loaded = UniversalArtifactV3::load_verified(&tmp, Some(sk.verifying_key().as_bytes())).unwrap();
        assert_eq!(loaded.tensor_slice("dummy").unwrap(), &[0xab; 16]);

        // Tamper 1 byte in payload -> MUST fail verification!
        let mut raw = std::fs::read(&tmp).unwrap();
        let mid = raw.len() - 105;
        raw[mid] ^= 0x01;
        std::fs::write(&tmp, &raw).unwrap();
        assert!(UniversalArtifactV3::load_verified(&tmp, None).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
