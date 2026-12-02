//! Phase 9 Track T/R Benchmark Binary:
//! Benchmarks `CompactMpcV9` (`ExactPretrained`, `PolySiLuOnly`, `FullCryptoFriendly`)
//! vs Phase 5 baseline on REAL compiled `.l0pksh02` shards (`SmolLM2-135M`, `SmolLM2-360M`,
//! `Qwen2.5-1.5B`, `Qwen2.5-7B`) and emits `results/phase9_runs/track_t_compact_v9.json`.

use anyhow::Result;
use latent0_pkshard::artifact::CompiledShard;
use latent0_pkshard::p2p::MemPeerChannel;
use latent0_pkshard::phase9_compact::{CompactV9Metrics, CompactV9Mode, bench_compact_v9_shards};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Serialize)]
struct TrackTReport {
    seq_len: usize,
    results: Vec<CompactV9Metrics>,
    kv_scaling_135m: Vec<CompactV9Metrics>,
}

fn load_shards(dir: &str) -> Result<Vec<Arc<CompiledShard>>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("l0pksh02"))
        .collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        out.push(Arc::new(CompiledShard::load_verified(&p, None)?));
    }
    Ok(out)
}

fn main() -> Result<()> {
    let seq_len = 16usize;
    let models = [
        ("SmolLM2-135M", ".latent0-shards/smollm2-135m-2s", true),
        ("SmolLM2-360M", ".latent0-shards/smollm2-360m-2s", true),
        ("Qwen2.5-1.5B", ".latent0-shards/qwen25-1.5b-2s", false),
        ("Qwen2.5-7B", ".latent0-shards/qwen25-7b-4s", false),
    ];

    let mut results = Vec::new();
    for (name, dir, do_ref) in models {
        if !std::path::Path::new(dir).exists() {
            eprintln!("[skip] {name} not found at {dir}");
            continue;
        }
        let shards = load_shards(dir)?;
        let d = shards[0].header.model_arch.hidden_size;
        let x_plain: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.13).sin() * 0.04).collect();

        for mode in [
            CompactV9Mode::ExactPretrained,
            CompactV9Mode::PolySiLuOnly,
            CompactV9Mode::FullCryptoFriendly,
        ] {
            let (c0, c1) = MemPeerChannel::pair();
            let (_recon, m) = bench_compact_v9_shards(
                name,
                &shards,
                mode,
                seq_len,
                &x_plain,
                c0,
                c1,
                do_ref && mode == CompactV9Mode::ExactPretrained,
            )?;
            println!(
                "{:<13} | {:<20} | wire={:6.2} MB | rds={:4} | offline={:7.1} MB | wall={:7.1} ms ({:5.2} t/s) | cos={:.5}",
                m.model_name,
                format!("{:?}", m.mode),
                m.online_wire_mb,
                m.sequential_rounds,
                m.offline_prep_bytes as f64 / 1e6,
                m.wall_ms,
                m.tok_s_0ms,
                m.hidden_cosine_vs_fp64,
            );
            results.push(m);
        }
    }

    // Prove O(1) KV wire scaling on SmolLM2-135M across seq = 16, 64, 256, 512!
    let mut kv_scaling_135m = Vec::new();
    if std::path::Path::new(".latent0-shards/smollm2-135m-2s").exists() {
        let shards = load_shards(".latent0-shards/smollm2-135m-2s")?;
        let d = shards[0].header.model_arch.hidden_size;
        let x_plain: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.13).sin() * 0.35).collect();
        for &s in &[16usize, 64, 256, 512] {
            let (c0, c1) = MemPeerChannel::pair();
            let (_r, m) = bench_compact_v9_shards(
                "SmolLM2-135M",
                &shards,
                CompactV9Mode::FullCryptoFriendly,
                s,
                &x_plain,
                c0,
                c1,
                false,
            )?;
            println!(
                "KV-SCALE 135M | seq={:3} | wire={:6.2} MB | rds={:4} | wall={:6.1} ms",
                s, m.online_wire_mb, m.sequential_rounds, m.wall_ms
            );
            kv_scaling_135m.push(m);
        }
    }

    std::fs::create_dir_all("results/phase9_runs")?;
    let report = TrackTReport { seq_len, results, kv_scaling_135m };
    std::fs::write(
        "results/phase9_runs/track_t_compact_v9.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("Wrote results/phase9_runs/track_t_compact_v9.json");
    Ok(())
}
