//! Standalone Self-Contained Larger-Than-Memory Streaming Executable Runner (`latent-stream-run`).
//!
//! When bundled with a `.latent` v3 model (`L0BUNDL3` trailer), this single binary executes models
//! **larger than available RAM** by streaming 4 KiB page-aligned layer chunks directly out of
//! itself (`mmap-evict`, double-buffered `pread-ring`, `zstd-ring`, or `hybrid --ram-budget-mib N`)
//! and immediately unloading processed chunks to hold `VmHWM` strictly under budget!

use anyhow::{Context, Result, bail};
use model_compiler::latent_v3::LatentV3Handle;
use model_runtime::stream_exec::{StreamMode, run_streaming_v3};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let exe = std::env::current_exe()?;

    // Check if THIS executable itself has an embedded L0BUNDL3 payload!
    let (pkg_path, rest) = if LatentV3Handle::open_embedded_or_file(&exe).is_ok() {
        (exe.clone(), &args[1..])
    } else {
        if args.len() < 2 {
            eprintln!("Usage:\n  latent-stream-run <model.v3.latent> [--stream-mode resident|mmap-evict|pread-ring|zstd-ring|hybrid] [--ram-budget-mib N] [--threads N] [--prompt <text>] [--max-tokens N] [--drop-cache]\n  latent-stream-run <model.v3.latent> inspect");
            std::process::exit(1);
        }
        (PathBuf::from(&args[1]), &args[2..])
    };

    if rest.first().map(|s| s.as_str()) == Some("inspect") {
        let h = LatentV3Handle::open_embedded_or_file(&pkg_path)?;
        println!(
            "Model: {}\nFormat: .latent v{}\nWeightMode: {:?} (group_size={})\nLayers: {} | MaxLayerRaw: {:.2} MiB | TotalWeights: {:.2} MiB\nFileSize: {:.2} MiB (EmbeddedCode: {:.2} MiB)",
            h.manifest.arch.model_id,
            h.manifest.format_version,
            h.manifest.weight_mode,
            h.manifest.group_size,
            h.manifest.layer_chunks.len(),
            h.manifest.max_layer_raw_bytes as f64 / 1048576.0,
            h.manifest.total_weight_bytes as f64 / 1048576.0,
            h.file_bytes as f64 / 1048576.0,
            h.code_bytes as f64 / 1048576.0,
        );
        return Ok(());
    }

    let mut mode_str = "pread-ring".to_string();
    let mut ram_budget_mib = 512usize;
    let mut threads = 4usize;
    let mut max_tokens = 32usize;
    let mut drop_cache = false;
    let mut json_out = false;
    let mut prompt = "Explain how photosynthesis works in two clear sentences:".to_string();

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--stream-mode" => { mode_str = rest.get(i + 1).context("--stream-mode")?.clone(); i += 2; }
            "--ram-budget-mib" => { ram_budget_mib = rest.get(i + 1).context("--ram-budget-mib")?.parse()?; i += 2; }
            "--threads" => { threads = rest.get(i + 1).context("--threads")?.parse()?; i += 2; }
            "--max-tokens" => { max_tokens = rest.get(i + 1).context("--max-tokens")?.parse()?; i += 2; }
            "--prompt" => { prompt = rest.get(i + 1).context("--prompt")?.clone(); i += 2; }
            "--drop-cache" => { drop_cache = true; i += 1; }
            "--json" => { json_out = true; i += 1; }
            other => bail!("unknown arg '{other}'"),
        }
    }

    let mode = match mode_str.as_str() {
        "resident" => StreamMode::Resident,
        "mmap-evict" => StreamMode::MmapEvict,
        "pread-ring" => StreamMode::PreadRing,
        "zstd-ring" => StreamMode::ZstdRing,
        "hybrid" => StreamMode::Hybrid { ram_budget_mib },
        other => bail!("unknown --stream-mode '{other}'"),
    };

    let res = run_streaming_v3(&pkg_path, mode, &prompt, max_tokens, threads, drop_cache)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else {
        println!("{}", res.generated_text);
        eprintln!(
            "\n[latent-stream-run] model={} mode={} weight={} file={:.1}MiB max_layer={:.1}MiB pinned={}/{} startup={:.1}ms ttft={:.1}ms decode={:.2}tok/s peak_rss={:.1}MiB cur_rss={:.1}MiB stream={:.2}GB/s",
            res.model, res.mode, res.weight_mode, res.file_mib, res.max_layer_mib,
            res.pinned_layers, res.total_layers, res.startup_ms, res.ttft_ms, res.decode_tps,
            res.peak_rss_mib, res.current_rss_mib, res.effective_stream_gbs
        );
    }
    Ok(())
}
