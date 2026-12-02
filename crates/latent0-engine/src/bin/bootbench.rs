//! Time one CKKS bootstrap with poulpy's production presets (needed for a fully
//! non-interactive encrypted transformer: refresh ciphertext budget on the server).
use poulpy_ckks::presets::bootstrapping as presets;
use poulpy_ckks::test_suite::presets::{BootstrappingPresetRun, preset_for_backend};
use std::time::Instant;

type BE = latent0_engine::engine::BE;

fn main() -> anyhow::Result<()> {
    let which = std::env::args().nth(1).unwrap_or_else(|| "n15".into());
    let preset = match which.as_str() {
        "n15" => presets::n15_d35_k180_p18_c2s()?,
        "n16" => presets::n16_d35_k636_p20_c2s()?,
        _ => anyhow::bail!("n15|n16"),
    };
    let preset = preset_for_backend::<BE, poulpy_cpu_avx::NTT4x30CIAvxRayon>(&preset)?;
    println!("preset {} N={} log_delta={} output_k={} input_k={}", preset.name(), preset.n(), preset.log_delta(), preset.output_k(), preset.input_k());
    let t = Instant::now();
    let mut run: BootstrappingPresetRun<BE> = BootstrappingPresetRun::setup(preset);
    println!("setup (keys + context + 1 warm-up bootstrap): {:.1}s, rss {:.2} GB", t.elapsed().as_secs_f64(), latent0_engine::engine::rss_bytes() as f64 / 1e9);
    for i in 0..3 {
        let t = Instant::now();
        run.bootstrap();
        println!("bootstrap {i}: {:.2}s", t.elapsed().as_secs_f64());
    }
    let (re, _im) = run.precision();
    println!("precision: {re:?}");
    Ok(())
}
