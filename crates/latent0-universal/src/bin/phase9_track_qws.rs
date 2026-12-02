//! Phase 9 Track Q, W & S Runner:
//! Executes real Cryptography-Friendly Transformations + Teacher-Guided Ridge Reconstruction
//! on `SmolLM2-135M-Instruct` and `SmolLM2-360M-Instruct`, plus Track S real 32-expert MoE
//! (`ibm-granite/granite-3.1-1b-a400m-instruct`) and emits `results/phase9_runs/track_qws_transforms.json`.

use anyhow::Result;
use latent0_universal::phase9_crypto_friendly::{
    MoeProtectedAnalysis, TransformEvalResult, run_track_qw_on_model, run_track_s_granite_moe,
};
use serde::Serialize;

#[derive(Serialize)]
struct TrackQwsReport {
    smollm2_135m: Vec<TransformEvalResult>,
    smollm2_360m: Vec<TransformEvalResult>,
    granite_moe_track_s: MoeProtectedAnalysis,
}

fn main() -> Result<()> {
    println!("=== Phase 9 Track Q & W: Real SmolLM2-135M-Instruct ===");
    let r135 = run_track_qw_on_model("HuggingFaceTB/SmolLM2-135M-Instruct")?;

    println!("\n=== Phase 9 Track Q & W: Real SmolLM2-360M-Instruct ===");
    let r360 = run_track_qw_on_model("HuggingFaceTB/SmolLM2-360M-Instruct")?;

    println!("\n=== Phase 9 Track S: Real Granite-3.1-1B-A400M-Instruct (32-Expert MoE) ===");
    let moe = run_track_s_granite_moe()?;

    std::fs::create_dir_all("results/phase9_runs")?;
    let report = TrackQwsReport {
        smollm2_135m: r135,
        smollm2_360m: r360,
        granite_moe_track_s: moe,
    };
    std::fs::write(
        "results/phase9_runs/track_qws_transforms.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Wrote results/phase9_runs/track_qws_transforms.json");
    Ok(())
}
