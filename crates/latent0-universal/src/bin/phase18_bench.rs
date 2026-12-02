//! Phase 18 Benchmark Runner (`phase18-bench`).

use anyhow::Result;
use latent0_gpu::phase18_hw_adaptive::run_full_phase18_suite;
use std::path::PathBuf;

fn main() -> Result<()> {
    let out_dir = PathBuf::from("results/phase18_runs");
    std::fs::create_dir_all(&out_dir)?;

    println!("=== Latent0 Phase 18: Physical Hardware Acceleration & Adaptive VRAM Compiler ===");
    let summary = run_full_phase18_suite()?;

    let hw = &summary.local_hardware;
    println!(
        "\n[1] Local Hardware Probe: arch={} os={} cpus={} avx2={} fma={} ram={:.1}GB | wgpu={} physical_gpu={} sw_emu={}",
        hw.arch, hw.os, hw.logical_cpus, hw.has_avx2, hw.has_fma, hw.host_ram_gb,
        hw.wgpu_adapter_name, hw.is_physical_gpu, hw.is_software_emulator,
    );
    println!("  NOTE: {}", hw.honesty_warning);

    let g = &summary.gpu_resident_recurrent_bench;
    println!(
        "\n[2] GPU-Resident Persistent Encrypted State (T={} tok, B={} batch, {} limbs x N={}):",
        g.sequential_tokens, g.batch_requests, g.rns_limbs, g.ring_n
    );
    println!(
        "  intermediate_host_copies={} | residues_verified={} | bit_exact={} | cpu={:.2}ms | wgpu={:.2}ms",
        g.intermediate_host_copies, g.total_residues_verified, g.bit_exact_vs_cpu, g.cpu_ref_ms, g.wgpu_dispatch_ms
    );

    println!("\n[3] 6-Tier Consumer VRAM Hardware-Adaptive Plans (Analytical GPU Projections):");
    for p in &summary.six_tier_vram_plans {
        println!(
            "  {:2}GB | {:46} | {:24} | batch={:2} | vram={:.1}GB | est~={:.1} tok/s",
            p.vram_gb, p.profile_name, p.shard_storage_encoding, p.max_concurrent_encrypted_batch,
            p.resident_vram_gb, p.est_analytical_tok_s
        );
    }

    let path = out_dir.join("phase18_physical_hw_accel.json");
    std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;
    println!("\nWrote {}", path.display());
    Ok(())
}
