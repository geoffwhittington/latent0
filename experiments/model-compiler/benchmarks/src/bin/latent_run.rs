//! Standalone `.latent` v1/v2 model runner & self-contained executable runtime (Phase 2).
//!
//! Uses the Phase 2 zero-allocation fused runtime (`FastLlamaModel`), defaults to physical core
//! count (4 threads on 4C/8T CPUs to avoid hyperthreading regression!), and supports OpenAI-compatible
//! local-only (`127.0.0.1`) HTTP WITH real Server-Sent Events (`stream: true`)!

use anyhow::{Context, Result, bail};
use model_compiler::format::LatentPackage;
use model_runtime::fast_llm::{load_fast_latent_model, serve_fast_local_http};
use model_runtime::llm::process_rss_bytes;
use std::path::PathBuf;
use std::time::Instant;

fn default_physical_threads() -> usize {
    // Track E finding: physical cores (logical/2 on HT CPUs) beat hyperthreading by 11-18%!
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    (logical / 2).clamp(1, 8)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let exe = std::env::current_exe()?;

    let t_start = Instant::now();
    let (pkg, code_bytes, rest_args) = if let Some((p, cb)) = LatentPackage::load_embedded_from_exe(&exe)? {
        (p, cb, &args[1..])
    } else {
        if args.len() < 2 {
            eprintln!("Usage:\n  latent-run <model.latent> [--prompt <text>] [--max-tokens N] [--threads N|--single-thread]\n  latent-run <model.latent> serve --host 127.0.0.1 --port 8080\n  latent-run <model.latent> inspect");
            std::process::exit(1);
        }
        let pkg_path = PathBuf::from(&args[1]);
        let cb = std::fs::metadata(&exe)?.len() as usize;
        (LatentPackage::load_file(&pkg_path)?, cb, &args[2..])
    };

    if rest_args.first().map(|s| s.as_str()) == Some("inspect") {
        println!("{}", serde_json::to_string_pretty(&pkg.manifest)?);
        println!(
            "\nPackage SHA-256: {}\nFormat version: v{}\nExecutable code bytes: {} ({:.2} MiB)\nCompiled package bytes: {} ({:.2} MiB)",
            pkg.file_sha256,
            pkg.manifest.format_version,
            code_bytes,
            code_bytes as f64 / 1048576.0,
            pkg.package_bytes,
            pkg.package_bytes as f64 / 1048576.0
        );
        return Ok(());
    }

    let mut threads = default_physical_threads();
    let mut prompt = "Explain how photosynthesis works in two sentences:".to_string();
    let mut max_tokens = 48usize;
    let mut serve_mode = false;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;

    let mut i = 0;
    while i < rest_args.len() {
        match rest_args[i].as_str() {
            "serve" => {
                serve_mode = true;
                i += 1;
            }
            "--prompt" => {
                prompt = rest_args.get(i + 1).context("--prompt requires value")?.clone();
                i += 2;
            }
            "--max-tokens" => {
                max_tokens = rest_args.get(i + 1).context("--max-tokens")?.parse()?;
                i += 2;
            }
            "--host" => {
                host = rest_args.get(i + 1).context("--host")?.clone();
                i += 2;
            }
            "--port" => {
                port = rest_args.get(i + 1).context("--port")?.parse()?;
                i += 2;
            }
            "--threads" => {
                threads = rest_args.get(i + 1).context("--threads")?.parse()?;
                i += 2;
            }
            "--single-thread" => {
                threads = 1;
                i += 1;
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let model = load_fast_latent_model(&pkg)?;
    let startup_ms = t_start.elapsed().as_secs_f64() * 1e3;

    if serve_mode {
        eprintln!(
            "Startup: {:.1} ms | Threads: {} | Exe code: {:.2} MiB | Package: {:.2} MiB",
            startup_ms,
            threads,
            code_bytes as f64 / 1048576.0,
            pkg.package_bytes as f64 / 1048576.0
        );
        return serve_fast_local_http(&model, &host, port, threads);
    }

    let (text, ids, ttft_ms, prefill_tps, decode_tps) = model.generate_with_threads(&prompt, max_tokens, threads)?;
    let (hwm, rss) = process_rss_bytes();
    println!("{text}");
    eprintln!(
        "\n[latent-run] profile={} threads={} startup={:.1}ms ttft={:.1}ms prefill={:.1}tok/s decode={:.1}tok/s tokens={} peak_rss={:.1}MiB rss={:.1}MiB code={:.2}MiB pkg={:.2}MiB",
        pkg.manifest.hardware.compile_profile,
        threads,
        startup_ms,
        ttft_ms,
        prefill_tps,
        decode_tps,
        ids.len(),
        hwm as f64 / 1048576.0,
        rss as f64 / 1048576.0,
        code_bytes as f64 / 1048576.0,
        pkg.package_bytes as f64 / 1048576.0,
    );
    Ok(())
}
