//! Phase 8 (§32): Universal Control-Plane DAG Scheduler across Heterogeneous Hardware Targets,
//! Security Modes, Artifact Cache Locality, Metro Pools, and Operator Trust Domains.
//!
//! Strictly control-plane only (`0 B` of prompts, activations, or media ever enter the scheduler!).

use crate::ir::SecurityMode;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UniversalWorkerDescriptor {
    pub worker_id: String,
    pub operator_domain: String, // distinct operator/ASN/org trust domain
    pub metro: String,
    pub hardware_targets: Vec<String>, // e.g. ["x86_64-linux-avx2", "nvidia-cuda"]
    pub supported_security_modes: Vec<SecurityMode>,
    pub cached_artifacts: Vec<String>,
    pub free_ram_mb: u64,
    pub active_jobs: u32,
}

/// Phase 14 heterogeneous cross-vendor GPU/CPU DAG scheduler helper:
/// allows Lane 0 and Lane 1 to run on different hardware backends (e.g. `nvidia-cuda` + `amd-rocm-hip`
/// or `apple-metal` + `vulkan-compute` + CPU fallback) under the identical `L0PTEN14` protected tensor
/// contract while preserving strict distinct `operator_domain` separation and `0 B` coordinator data plane.
pub fn plan_heterogeneous_accel_stage(
    workers: &[UniversalWorkerDescriptor],
    stage_name: &str,
    artifact_id: &str,
    security_mode: SecurityMode,
    accepted_targets: &[&str],
    required_ram_mb: u64,
) -> Result<ScheduledStage> {
    let mut eligible: Vec<&UniversalWorkerDescriptor> = workers
        .iter()
        .filter(|w| {
            w.free_ram_mb >= required_ram_mb
                && w.supported_security_modes.contains(&security_mode)
                && w.hardware_targets
                    .iter()
                    .any(|t| accepted_targets.iter().any(|acc| acc == t))
        })
        .collect();
    eligible.sort_by_key(|w| {
        let cold = if w.cached_artifacts.iter().any(|a| a == artifact_id) { 0u8 } else { 1u8 };
        (cold, w.active_jobs, std::cmp::Reverse(w.free_ram_mb))
    });
    match security_mode {
        SecurityMode::PkSealedMpc2P => {
            ensure!(eligible.len() >= 2, "stage '{stage_name}' needs >= 2 eligible heterogeneous workers");
            let p0 = eligible[0];
            let p1 = eligible
                .iter()
                .copied()
                .find(|w| w.worker_id != p0.worker_id && w.operator_domain != p0.operator_domain)
                .ok_or_else(|| anyhow::anyhow!("no distinct operator domain for heterogeneous 2PC stage '{stage_name}'"))?;
            let warm = [p0, p1]
                .iter()
                .filter(|w| w.cached_artifacts.iter().any(|a| a == artifact_id))
                .count();
            Ok(ScheduledStage {
                stage_index: 0,
                stage_name: stage_name.into(),
                artifact_id: artifact_id.into(),
                security_mode,
                hardware_target: format!(
                    "heterogeneous({}+{})",
                    p0.hardware_targets.first().cloned().unwrap_or_default(),
                    p1.hardware_targets.first().cloned().unwrap_or_default()
                ),
                party_workers: vec![p0.worker_id.clone(), p1.worker_id.clone()],
                warm_cache_hits: warm,
            })
        }
        _ => {
            let w = eligible.first().copied().ok_or_else(|| anyhow::anyhow!("no eligible worker for '{stage_name}'"))?;
            Ok(ScheduledStage {
                stage_index: 0,
                stage_name: stage_name.into(),
                artifact_id: artifact_id.into(),
                security_mode,
                hardware_target: w.hardware_targets.first().cloned().unwrap_or_default(),
                party_workers: vec![w.worker_id.clone()],
                warm_cache_hits: usize::from(w.cached_artifacts.iter().any(|a| a == artifact_id)),
            })
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UniversalStageReq {
    pub stage_index: u16,
    pub stage_name: String,
    pub artifact_id: String,
    pub required_hardware_target: String,
    pub required_security_mode: SecurityMode,
    pub required_ram_mb: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScheduledStage {
    pub stage_index: u16,
    pub stage_name: String,
    pub artifact_id: String,
    pub security_mode: SecurityMode,
    pub hardware_target: String,
    pub party_workers: Vec<String>, // 1 worker for NativeLocal/PrivatePool, 2 distinct-domain workers for PkSealedMpc2P
    pub warm_cache_hits: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UniversalDagPlan {
    pub plan_id: String,
    pub stages: Vec<ScheduledStage>,
    pub coordinator_data_plane_bytes: u64,
}

/// Schedule a multi-stage heterogeneous DAG across contributor workers without ever inspecting
/// prompts, activations, or media. Enforces:
/// - Exact `hardware_target` match
/// - Exact `SecurityMode` capability match (never downgrades!)
/// - Strict distinct `operator_domain` separation between P0 and P1 for `PkSealedMpc2P`
/// - Warm artifact cache affinity + metro co-location + lowest active load
pub fn plan_universal_dag(
    workers: &[UniversalWorkerDescriptor],
    stages: &[UniversalStageReq],
    preferred_metro: Option<&str>,
) -> Result<UniversalDagPlan> {
    ensure!(!stages.is_empty(), "DAG must contain at least one stage");
    let mut out = Vec::with_capacity(stages.len());

    for st in stages {
        let mut eligible: Vec<&UniversalWorkerDescriptor> = workers
            .iter()
            .filter(|w| {
                w.free_ram_mb >= st.required_ram_mb
                    && w.hardware_targets.iter().any(|h| h == &st.required_hardware_target)
                    && w.supported_security_modes.contains(&st.required_security_mode)
            })
            .collect();

        // Score: warm artifact cache hit > metro match > lowest active jobs > highest free RAM
        eligible.sort_by_key(|w| {
            let cold = if w.cached_artifacts.iter().any(|a| a == &st.artifact_id) { 0u8 } else { 1u8 };
            let metro_pen = match preferred_metro {
                Some(m) if w.metro == m => 0u8,
                Some(_) => 1u8,
                None => 0u8,
            };
            (cold, metro_pen, w.active_jobs, std::cmp::Reverse(w.free_ram_mb))
        });

        match st.required_security_mode {
            SecurityMode::PkSealedMpc2P => {
                if eligible.len() < 2 {
                    bail!(
                        "stage '{}' requires PkSealedMpc2P on target '{}' ({} MB), found only {} eligible workers",
                        st.stage_name,
                        st.required_hardware_target,
                        st.required_ram_mb,
                        eligible.len()
                    );
                }
                let p0 = eligible[0];
                let p1 = eligible
                    .iter()
                    .copied()
                    .find(|w| w.worker_id != p0.worker_id && w.operator_domain != p0.operator_domain)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "stage '{}' cannot satisfy distinct operator trust domains for PkSealedMpc2P (all eligible workers share '{}')",
                            st.stage_name,
                            p0.operator_domain
                        )
                    })?;
                let warm = [p0, p1]
                    .iter()
                    .filter(|w| w.cached_artifacts.iter().any(|a| a == &st.artifact_id))
                    .count();
                out.push(ScheduledStage {
                    stage_index: st.stage_index,
                    stage_name: st.stage_name.clone(),
                    artifact_id: st.artifact_id.clone(),
                    security_mode: st.required_security_mode,
                    hardware_target: st.required_hardware_target.clone(),
                    party_workers: vec![p0.worker_id.clone(), p1.worker_id.clone()],
                    warm_cache_hits: warm,
                });
            }
            SecurityMode::NativeLocal | SecurityMode::PrivatePool | SecurityMode::SingleWorkerFhe => {
                let w = eligible.first().copied().ok_or_else(|| {
                    anyhow::anyhow!(
                        "no eligible worker for stage '{}' (target='{}', mode={:?}, ram={} MB)",
                        st.stage_name,
                        st.required_hardware_target,
                        st.required_security_mode,
                        st.required_ram_mb
                    )
                })?;
                let warm = usize::from(w.cached_artifacts.iter().any(|a| a == &st.artifact_id));
                out.push(ScheduledStage {
                    stage_index: st.stage_index,
                    stage_name: st.stage_name.clone(),
                    artifact_id: st.artifact_id.clone(),
                    security_mode: st.required_security_mode,
                    hardware_target: st.required_hardware_target.clone(),
                    party_workers: vec![w.worker_id.clone()],
                    warm_cache_hits: warm,
                });
            }
            other => bail!("security mode {:?} is not schedulable yet", other),
        }
    }

    Ok(UniversalDagPlan {
        plan_id: format!("dag_{}", uuid::Uuid::new_v4().simple()),
        stages: out,
        coordinator_data_plane_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn universal_dag_scheduler_enforces_hardware_security_and_trust_domains() {
        let workers = vec![
            UniversalWorkerDescriptor {
                worker_id: "w-gpu-a".into(),
                operator_domain: "op-alpha".into(),
                metro: "eu-west".into(),
                hardware_targets: vec!["nvidia-cuda".into(), "x86_64-linux-avx2".into()],
                supported_security_modes: vec![SecurityMode::NativeLocal, SecurityMode::PrivatePool],
                cached_artifacts: vec!["art-sd-unet".into()],
                free_ram_mb: 24_000,
                active_jobs: 0,
            },
            UniversalWorkerDescriptor {
                worker_id: "w-cpu-a".into(),
                operator_domain: "op-alpha".into(),
                metro: "eu-west".into(),
                hardware_targets: vec!["x86_64-linux-avx2".into()],
                supported_security_modes: vec![SecurityMode::NativeLocal, SecurityMode::PkSealedMpc2P],
                cached_artifacts: vec!["art-laya-scorer".into()],
                free_ram_mb: 8_000,
                active_jobs: 0,
            },
            UniversalWorkerDescriptor {
                worker_id: "w-cpu-b".into(),
                operator_domain: "op-beta".into(),
                metro: "eu-west".into(),
                hardware_targets: vec!["x86_64-linux-avx2".into()],
                supported_security_modes: vec![SecurityMode::NativeLocal, SecurityMode::PkSealedMpc2P],
                cached_artifacts: vec!["art-laya-scorer".into()],
                free_ram_mb: 8_000,
                active_jobs: 0,
            },
        ];

        // Compound DAG: GPU diffusion stage + distinct-operator 2PC Laya decision stage!
        let plan = plan_universal_dag(
            &workers,
            &[
                UniversalStageReq {
                    stage_index: 0,
                    stage_name: "sd_unet".into(),
                    artifact_id: "art-sd-unet".into(),
                    required_hardware_target: "nvidia-cuda".into(),
                    required_security_mode: SecurityMode::PrivatePool,
                    required_ram_mb: 4_000,
                },
                UniversalStageReq {
                    stage_index: 1,
                    stage_name: "laya_2pc".into(),
                    artifact_id: "art-laya-scorer".into(),
                    required_hardware_target: "x86_64-linux-avx2".into(),
                    required_security_mode: SecurityMode::PkSealedMpc2P,
                    required_ram_mb: 2_000,
                },
            ],
            Some("eu-west"),
        )
        .unwrap();

        assert_eq!(plan.coordinator_data_plane_bytes, 0);
        assert_eq!(plan.stages[0].party_workers, vec!["w-gpu-a"]);
        assert_eq!(plan.stages[1].party_workers, vec!["w-cpu-a", "w-cpu-b"]);
        assert_eq!(plan.stages[1].warm_cache_hits, 2);

        // Requesting 2PC on nvidia-cuda (only 1 non-2PC GPU worker) MUST fail loudly!
        assert!(plan_universal_dag(
            &workers,
            &[UniversalStageReq {
                stage_index: 0,
                stage_name: "bad_2pc".into(),
                artifact_id: "art-sd-unet".into(),
                required_hardware_target: "nvidia-cuda".into(),
                required_security_mode: SecurityMode::PkSealedMpc2P,
                required_ram_mb: 1_000,
            }],
            None,
        ).is_err());

        // Phase 14 heterogeneous 2PC: NVIDIA CUDA / CPU / AMD workers collaborate across distinct domains!
        let het_workers = vec![
            UniversalWorkerDescriptor {
                worker_id: "w-nv".into(),
                operator_domain: "op-nv".into(),
                metro: "eu-west".into(),
                hardware_targets: vec!["nvidia-cuda".into()],
                supported_security_modes: vec![SecurityMode::PkSealedMpc2P],
                cached_artifacts: vec!["art-qwen7b-s0".into()],
                free_ram_mb: 6_144,
                active_jobs: 0,
            },
            UniversalWorkerDescriptor {
                worker_id: "w-amd".into(),
                operator_domain: "op-amd".into(),
                metro: "eu-west".into(),
                hardware_targets: vec!["amd-rocm-hip".into()],
                supported_security_modes: vec![SecurityMode::PkSealedMpc2P],
                cached_artifacts: vec!["art-qwen7b-s0".into()],
                free_ram_mb: 8_192,
                active_jobs: 0,
            },
        ];
        let st = plan_heterogeneous_accel_stage(
            &het_workers,
            "qwen7b_het_2pc",
            "art-qwen7b-s0",
            SecurityMode::PkSealedMpc2P,
            &["nvidia-cuda", "amd-rocm-hip", "apple-metal", "vulkan-compute", "cpu-simd-exact"],
            4_096,
        )
        .unwrap();
        assert_eq!(st.party_workers.len(), 2);
        assert!(st.hardware_target.contains("heterogeneous("));

        // Phase 15 Single-Worker FHE: schedules on a SINGLE untrusted worker with ZERO operator pair & ZERO metro constraint!
        let solo_fhe_worker = vec![UniversalWorkerDescriptor {
            worker_id: "w-solo-fhe-rtx".into(),
            operator_domain: "op-solo".into(),
            metro: "any-geo-remote".into(),
            hardware_targets: vec!["nvidia-cuda".into()],
            supported_security_modes: vec![SecurityMode::SingleWorkerFhe],
            cached_artifacts: vec!["art-laya-fhe-head".into()],
            free_ram_mb: 8_192,
            active_jobs: 0,
        }];
        let fhe_plan = plan_universal_dag(
            &solo_fhe_worker,
            &[UniversalStageReq {
                stage_index: 0,
                stage_name: "laya_single_worker_fhe".into(),
                artifact_id: "art-laya-fhe-head".into(),
                required_hardware_target: "nvidia-cuda".into(),
                required_security_mode: SecurityMode::SingleWorkerFhe,
                required_ram_mb: 1_024,
            }],
            None,
        )
        .unwrap();
        assert_eq!(fhe_plan.coordinator_data_plane_bytes, 0);
        assert_eq!(fhe_plan.stages[0].party_workers, vec!["w-solo-fhe-rtx"]);
        assert_eq!(fhe_plan.stages[0].security_mode, SecurityMode::SingleWorkerFhe);
    }
}
