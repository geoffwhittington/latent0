//! Phase 15C Live Compiler-Baking Research Lab Runner:
//! Runs ALL 12 compiler precompilation & shard-baking hypotheses (H1–H12) head-to-head on
//! REAL unmodified pretrained `state-spaces/mamba-130m-hf` weights and prints full A/B speedups!

use anyhow::{Context, Result};
use latent0_pkshard::phase15_baking_research::run_all_12_baking_experiments;
use safetensors::SafeTensors;
use std::path::Path;

fn load_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    Ok(t.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn main() -> Result<()> {
    println!("=== Latent0 Phase 15C — End-to-End Compiler Precompilation & Shard-Baking Research Lab ===");
    let mamba_dir = latent0_universal::resolve_model_dir("state-spaces/mamba-130m-hf")?;
    let raw = std::fs::read(mamba_dir.join("model.safetensors"))?;
    let st = SafeTensors::deserialize(&raw)?;

    let in_proj = load_f32(&st, "backbone.layers.0.mixer.in_proj.weight")?;
    let conv1d = load_f32(&st, "backbone.layers.0.mixer.conv1d.weight")?;
    let a_log = load_f32(&st, "backbone.layers.0.mixer.A_log")?;
    let d_skip_full = load_f32(&st, "backbone.layers.0.mixer.D")?;

    let d = 64usize;
    let mut w64 = vec![0.0f64; d * d];
    for r in 0..d { for c in 0..d { w64[r * d + c] = in_proj[r * 768 + c] as f64; } }
    let mut w768 = vec![0.0f64; 768 * 768];
    for r in 0..768 { for c in 0..768 { w768[r * 768 + c] = in_proj[r * 768 + c] as f64; } }
    let w_conv: Vec<f64> = (0..d).map(|r| conv1d[r * 4 + 3] as f64).collect();
    let a_bar: Vec<f64> = (0..d).map(|r| (-0.05 * (a_log[r * 16] as f64).exp()).exp()).collect();
    let d_skip: Vec<f64> = (0..d).map(|r| d_skip_full[r] as f64).collect();

    let rows = run_all_12_baking_experiments(&w64, &w768, &w_conv, &a_bar, &d_skip)?;
    for r in &rows {
        println!(
            "[{:3}] {:62} | {:28} -> {:32} | {:7.2}x | {:22} | {}",
            r.hypothesis_id, r.name, r.baseline_metric, r.optimized_metric, r.speedup_x, r.decision, r.accuracy_or_parity
        );
    }

    let out_dir = Path::new("results/phase15_runs");
    std::fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("phase15c_baking_research_lab.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&rows)?)?;
    println!("Wrote {}", out_path.display());
    Ok(())
}
