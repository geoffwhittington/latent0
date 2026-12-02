//! Phase 12 Benchmark Runner (`phase12-bench`):
//! Runs Production Laya 421M suite (accuracy, Brier, ECE, paraphrase robustness, 4-q batching,
//! live 0-round N=8192 CKKS scorer head), Decision Economics (1K..100M/day), 13-Modality Matrix,
//! Autonomous Job Windows, and Real Media Verification (SD-Turbo PNG + MMS-TTS WAV -> Whisper ASR).
//! Emits `results/phase12_runs/phase12_commercial_laya_multimodal.json`.

use anyhow::Result;
use ed25519_dalek::SigningKey;
use latent0_universal::phase12_commercial::{
    AutonomousJobPermit, AutonomousJobResult, DecisionEconomicsTier, LayaProductionSuiteReport,
    ModalityCapabilityRow, RealMediaVerification, build_13_modality_capability_matrix,
    build_decision_economics_model, run_laya_production_suite, run_real_media_verification,
};
use serde::Serialize;
use std::path::Path;

#[derive(Serialize)]
struct Phase12Report {
    laya_production_suite: LayaProductionSuiteReport,
    decision_economics: Vec<DecisionEconomicsTier>,
    modality_capability_matrix: Vec<ModalityCapabilityRow>,
    autonomous_job_windows: Vec<AutonomousJobResult>,
    real_media_verification: RealMediaVerification,
}

fn main() -> Result<()> {
    let sk = SigningKey::from_bytes(&[0xC1; 32]);
    let vk = sk.verifying_key();

    println!("=== Phase 12.1: Production Laya 421M System One Calibration & Multi-Mode Suite ===");
    let laya_rep = run_laya_production_suite(&sk)?;
    println!(
        "Laya 421M: nat_acc={:.1}% 2pc_acc={:.1}% | Brier nat={:.4} 2pc={:.4} ECE={:.4} | max_pdiff={:.6} | paraphrase={:.1}% | 1q={:.1}ms vs 4q={:.1}ms ({:.2}x amort) | CKKS-N8192 0-rd={:.1}ms ({:.1}KiB, err={:.2e})",
        laya_rep.native_accuracy_pct, laya_rep.protected_2pc_head_accuracy_pct,
        laya_rep.native_brier_score, laya_rep.protected_2pc_head_brier_score, laya_rep.native_ece,
        laya_rep.max_prob_diff_2pc_vs_native, laya_rep.paraphrase_consistency_pct,
        laya_rep.single_q_native_ms, laya_rep.batched_4q_native_ms, laya_rep.batching_amortization_x,
        laya_rep.ckks_n8192_0round_head_ms, laya_rep.ckks_n8192_0round_head_wire_bytes as f64 / 1024.0,
        laya_rep.ckks_n8192_0round_head_max_err,
    );

    println!("\n=== Phase 12.2: Decision-Model Economics (1K -> 100M decisions/day) ===");
    let econ = build_decision_economics_model(laya_rep.batched_4q_native_ms);
    for e in &econ {
        println!(
            "{:>11}/day | {:<52} | marginal=${:6.2}/M | blended=${:7.2}/M | vs $15/M={:.2}x",
            e.daily_decisions, e.mode, e.marginal_cost_per_million_usd, e.blended_cost_per_million_usd, e.cost_advantage_x
        );
    }

    println!("\n=== Phase 12.3: Autonomous Pre-Authorized Multi-Step Job Windows ===");
    let p_llm = AutonomousJobPermit::issue(&sk, "win-llm-32", "llm_32tok", 32, 60_000_000, 30_000, vec!["decode_step".into()]);
    let p_diff = AutonomousJobPermit::issue(&sk, "win-diff-4", "diffusion_4step", 4, 900_000_000, 60_000, vec!["denoise_step".into()]);
    let p_aud = AutonomousJobPermit::issue(&sk, "win-aud-1s", "audio_1s", 50, 80_000_000, 15_000, vec!["codec_frame".into()]);
    let p_laya = AutonomousJobPermit::issue(&sk, "win-laya-4q", "laya_batch", 4, 20_000_000, 5_000, vec!["score_question".into()]);
    let jobs = vec![
        p_llm.execute_bounded_window(&vk, &vec!["decode_step"; 32], Some(21))?,
        p_diff.execute_bounded_window(&vk, &["denoise_step"; 4], None)?,
        p_aud.execute_bounded_window(&vk, &vec!["codec_frame"; 50], None)?,
        p_laya.execute_bounded_window(&vk, &["score_question"; 4], None)?,
    ];
    for j in &jobs {
        println!(
            "Job {:<12} ({:<15}): steps={:2} | reason={:<16} | api_rtts={} | coord_data={} B",
            j.job_id, j.job_kind, j.steps_executed, j.terminated_reason, j.api_round_trips, j.coordinator_data_plane_bytes
        );
    }

    println!("\n=== Phase 12.4: Real Media Generation Verification (SD-Turbo PNG + MMS-TTS WAV -> Whisper ASR) ===");
    let media = run_real_media_verification(&sk, Path::new("results/phase12_runs/media"))?;
    println!(
        "SD-Turbo PNG: {} ({} B, {:.1}ms, std={:.1}, PkSealed refused={}) | MMS-TTS WAV: {} ({} B, {:.1}ms, dur={:.2}s, RTF={:.2}) | Whisper ASR ({:.1}ms): {:?}",
        media.image_png_path, media.image_png_bytes, media.image_256_2step_ms, media.image_pixel_stddev,
        media.image_pk_sealed_refused, media.tts_wav_path, media.tts_wav_bytes, media.tts_synth_ms,
        media.tts_audio_duration_s, media.tts_rtf, media.asr_ms, media.asr_transcript
    );

    let matrix = build_13_modality_capability_matrix();
    std::fs::create_dir_all("results/phase12_runs")?;
    let report = Phase12Report {
        laya_production_suite: laya_rep,
        decision_economics: econ,
        modality_capability_matrix: matrix,
        autonomous_job_windows: jobs,
        real_media_verification: media,
    };
    std::fs::write(
        "results/phase12_runs/phase12_commercial_laya_multimodal.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Wrote results/phase12_runs/phase12_commercial_laya_multimodal.json");
    Ok(())
}
