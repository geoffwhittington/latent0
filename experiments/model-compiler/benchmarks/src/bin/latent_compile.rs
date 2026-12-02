//! `latent-compile` CLI (Phase 1 & Phase 2): inspect HF/safetensors models, compile into `.latent` v2
//! packages with content-addressed compilation caching (`artifacts/compile_cache.json`), and bundle
//! standalone zero-dependency self-contained native executables!

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use model_compiler::basis::TransformedModel;
use model_compiler::cache::{CompileCache, CompileCacheEntry};
use model_compiler::exp_c_bitplane::BitplaneMatrix;
use model_compiler::format::{
    HardwareReqs, LatentPackageWriter, ModelArchMeta, bundle_standalone_executable,
};
use model_compiler::gptq::{BitplaneGrid, quantize_gptq_bitplane};
use model_compiler::quant_ext::{MatrixQ8, quantize_q4_mse};
use model_compiler::weights::{SafetensorsModel, find_hf_snapshot};
use model_runtime::calib_runner::collect_model_hessians;
use model_runtime::llm::{CompileProfile, compile_smollm2_to_latent};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(name = "latent-compile", about = "Latent0 Weight-Aware Native Model Compiler (Phase 2)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inspect model architecture and source SHA-256
    Inspect {
        #[arg(default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
    },
    /// Compile SmolLM2-135M into a `.latent` v2 package (and optional standalone native binary)
    Compile {
        /// Profile: uniform_q4 | superopt_exact | superopt_fast | superopt_compact |
        ///          p2_exact_fused | p2_quarot_b4 | p2_staircase_compact | p2_b3_compact
        #[arg(long, default_value = "p2_quarot_b4")]
        profile: String,
        #[arg(long, default_value = "artifacts/smollm2-p2.latent")]
        output: PathBuf,
        #[arg(long)]
        bundle_exe: Option<PathBuf>,
        #[arg(long)]
        runtime_bin: Option<PathBuf>,
        #[arg(long, default_value = "artifacts/compile_cache.json")]
        cache_path: PathBuf,
        #[arg(long, default_value = "results/p2_sensitivity_fisher.json")]
        sens_path: PathBuf,
    },
}

fn compile_phase2_smollm2(
    profile: &str,
    out: &Path,
    sens_path: &Path,
) -> Result<(model_compiler::format::LatentManifest, String, usize, f64, String)> {
    let t0 = Instant::now();
    let repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let snap = find_hf_snapshot(repo)?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(snap.join("config.json"))?)?;
    let st = SafetensorsModel::open_hf(repo)?;
    let src_sha = st.file_sha256();
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let arch = ModelArchMeta {
        model_id: repo.to_string(),
        source_sha256: src_sha.clone(),
        hidden_size: cfg["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: cfg["num_hidden_layers"].as_u64().unwrap() as usize,
        num_attention_heads: cfg["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10000.0),
        tie_word_embeddings: true,
        bos_token_id: cfg["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };
    let hw = HardwareReqs {
        arch: std::env::consts::ARCH.to_string(),
        required_features: vec!["avx2".into(), "fma".into(), "f16c".into()],
        compile_profile: profile.to_string(),
    };
    let mut writer = LatentPackageWriter::new(arch.clone(), hw, tok_bytes.clone());

    if profile == "p2_exact_fused" {
        let embed_m = st.load_matrix_2d("model.embed_tokens.weight")?;
        let final_norm = st.load_vec_1d("model.norm.weight")?;
        let head_bp = BitplaneMatrix::compile_exact_q4(&quantize_q4_mse(&embed_m));
        writer.add_bitplane("lm_head", &head_bp, true);
        writer.add_f32_vec("model.norm.weight", &final_norm);
        for l in 0..arch.num_hidden_layers {
            writer.add_f32_vec(&format!("model.layers.{l}.input_layernorm.weight"), &st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?);
            writer.add_f32_vec(&format!("model.layers.{l}.post_attention_layernorm.weight"), &st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?);
            for (suffix, use_bp) in [
                ("self_attn.q_proj.weight", true),
                ("self_attn.k_proj.weight", false),
                ("self_attn.v_proj.weight", false),
                ("self_attn.o_proj.weight", true),
                ("mlp.gate_proj.weight", true),
                ("mlp.up_proj.weight", true),
                ("mlp.down_proj.weight", false),
            ] {
                let name = format!("model.layers.{l}.{suffix}");
                let q4 = quantize_q4_mse(&st.load_matrix_2d(&name)?);
                if use_bp {
                    writer.add_bitplane(&name, &BitplaneMatrix::compile_exact_q4(&q4), true);
                } else {
                    writer.add_q4(&name, &q4);
                }
            }
        }
        let (man, sha, bytes) = writer.write_to_file(out)?;
        return Ok((man, sha, bytes, t0.elapsed().as_secs_f64(), src_sha));
    }

    // Tied-Head QuaRot + 12-domain Cholesky-Hessian GPTQ profiles!
    let seed = 0x90A7_0701u64;
    let mut tm = TransformedModel::load_original(&st, arch.num_hidden_layers, false, true)?;
    tm.apply_quarot_tied(true, seed)?;
    writer.residual_rot_seed = Some(seed);

    let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let hess = collect_model_hessians(&tm, &arch, &tok, 100)?;
    let nl = arch.num_hidden_layers;
    let attn_u: Vec<Vec<f64>> = (0..nl).into_par_iter().map(|l| hess.attn_in[l].cholesky_hinv(0.05)).collect();
    let o_u: Vec<Vec<f64>> = (0..nl).into_par_iter().map(|l| hess.o_in[l].cholesky_hinv(0.05)).collect();
    let mlp_u: Vec<Vec<f64>> = (0..nl).into_par_iter().map(|l| hess.mlp_in[l].cholesky_hinv(0.05)).collect();
    let down_u: Vec<Vec<f64>> = (0..nl).into_par_iter().map(|l| hess.down_in[l].cholesky_hinv(0.05)).collect();

    // Determine per-tensor bit width (`4` vs `3`)
    let mut tensor_bits = vec![4usize; nl * 7];
    match profile {
        "p2_quarot_b4" | "p2_quarot_b4_q8h" => {}
        "p2_b3_compact" => tensor_bits.fill(3),
        "p2_staircase_compact" => {
            // Drop the 99 least-sensitive tensors (by Fisher-KL/byte from saved profile, or MLP-mid fallback) to 3-bit BalancedOdd!
            if let Ok(txt) = std::fs::read_to_string(sens_path) {
                if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&txt) {
                    let mut order: Vec<(usize, f64)> = (0..nl * 7)
                        .map(|i| {
                            let kl = arr[i]["fisher_kl_b3"].as_f64().unwrap_or(1.0);
                            let saved = (arr[i]["bytes_b4"].as_u64().unwrap_or(1)
                                - arr[i]["bytes_b3"].as_u64().unwrap_or(0))
                            .max(1) as f64;
                            (i, kl / saved)
                        })
                        .collect();
                    order.sort_by(|a, b| a.1.total_cmp(&b.1));
                    for &(tidx, _) in order.iter().take(99) {
                        tensor_bits[tidx] = 3;
                    }
                }
            } else {
                for l in 4..26 {
                    tensor_bits[l * 7 + 4] = 3;
                    tensor_bits[l * 7 + 5] = 3;
                    tensor_bits[l * 7 + 6] = 3;
                }
            }
        }
        other => bail!("unknown Phase 2 profile '{other}'"),
    }

    if profile == "p2_quarot_b4_q8h" {
        let q8 = MatrixQ8::quantize_f32(&tm.embed_tokens);
        writer.add_q8("lm_head", &q8);
    } else {
        let q4 = quantize_q4_mse(&tm.embed_tokens);
        writer.add_bitplane("lm_head", &BitplaneMatrix::compile_exact_q4(&q4), true);
    }
    writer.add_f32_vec("model.norm.weight", &tm.final_norm);

    let suffixes = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    ];
    for l in 0..nl {
        let tl = &tm.layers[l];
        writer.add_f32_vec(&format!("model.layers.{l}.input_layernorm.weight"), &tl.input_norm);
        writer.add_f32_vec(&format!("model.layers.{l}.post_attention_layernorm.weight"), &tl.post_norm);
        if let Some(ref signs) = tl.down_hadamard_signs {
            writer.add_f32_vec(&format!("model.layers.{l}.mlp.down_hadamard_signs"), signs);
        }
        let mats = [&tl.q_proj, &tl.k_proj, &tl.v_proj, &tl.o_proj, &tl.gate_proj, &tl.up_proj, &tl.down_proj];
        let us: [&[f64]; 7] = [&attn_u[l], &attn_u[l], &attn_u[l], &o_u[l], &mlp_u[l], &mlp_u[l], &down_u[l]];
        let hds = [
            hess.attn_in[l].diag_h(),
            hess.attn_in[l].diag_h(),
            hess.attn_in[l].diag_h(),
            hess.o_in[l].diag_h(),
            hess.mlp_in[l].diag_h(),
            hess.mlp_in[l].diag_h(),
            hess.down_in[l].diag_h(),
        ];
        for p in 0..7 {
            let bits = tensor_bits[l * 7 + p];
            let grid = if bits == 4 { BitplaneGrid::TwosComplement } else { BitplaneGrid::BalancedOdd };
            let (cb, _) = quantize_gptq_bitplane(mats[p], bits, grid, Some(us[p]), Some(&hds[p]), 0.0);
            writer.add_calib_bitplane(&format!("model.layers.{l}.{}", suffixes[p]), &cb);
        }
    }

    let (man, sha, bytes) = writer.write_to_file(out)?;
    Ok((man, sha, bytes, t0.elapsed().as_secs_f64(), src_sha))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inspect { model } => {
            let snap = find_hf_snapshot(&model)?;
            let st = SafetensorsModel::open_hf(&model)?;
            let cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(snap.join("config.json"))?)?;
            println!("Model:   {model}");
            println!("Path:    {}", st.path.display());
            println!("SHA-256: {}", st.file_sha256());
            println!("Config:  {}", serde_json::to_string_pretty(&cfg)?);
        }
        Cmd::Compile {
            profile,
            output,
            bundle_exe,
            runtime_bin,
            cache_path,
            sens_path,
        } => {
            let (manifest, sha, bytes, secs, src_sha) = match profile.as_str() {
                "uniform_q4" | "superopt_exact" | "superopt_fast" | "superopt_compact" => {
                    let prof = match profile.as_str() {
                        "uniform_q4" => CompileProfile::UniformQ4,
                        "superopt_exact" => CompileProfile::SuperoptExact,
                        "superopt_fast" => CompileProfile::SuperoptFast,
                        _ => CompileProfile::SuperoptCompact,
                    };
                    let (m, s, b, t) = compile_smollm2_to_latent(prof, &output)?;
                    let src = m.arch.source_sha256.clone();
                    (m, s, b, t, src)
                }
                p2_prof => compile_phase2_smollm2(p2_prof, &output, &sens_path)?,
            };

            // Persist in content-addressed compilation cache (§15)
            let mut cache = CompileCache::load(&cache_path);
            let ckey = CompileCache::make_key(&src_sha, "x86_64_avx2_fma_f16c", "calib12_v1", &profile);
            cache.insert(CompileCacheEntry {
                cache_key: ckey.clone(),
                model_id: manifest.arch.model_id.clone(),
                model_sha256: src_sha,
                hw_isa: "x86_64_avx2_fma_f16c".into(),
                calib_hash: "calib12_v1".into(),
                profile: profile.clone(),
                output_path: output.display().to_string(),
                package_sha256: sha.clone(),
                package_bytes: bytes,
                compile_time_s: secs,
                backend_counts: manifest.backend_counts.clone(),
            });
            cache.save(&cache_path)?;

            println!("Compiled {} ({}) -> {}", manifest.arch.model_id, profile, output.display());
            println!("  Format version: v{}", manifest.format_version);
            println!("  Compile time:   {secs:.2} s");
            println!("  Package bytes:  {} ({:.2} MiB)", bytes, bytes as f64 / 1048576.0);
            println!("  Package SHA256: {sha}");
            println!("  Cache key:      {} (saved -> {})", &ckey[..16], cache_path.display());
            println!("  Backends used:  {:?}", manifest.backend_counts);

            if let Some(out_exe) = bundle_exe {
                let rt = runtime_bin.unwrap_or_else(|| {
                    std::env::current_exe()
                        .unwrap()
                        .parent()
                        .unwrap()
                        .join("latent-run")
                });
                let (code_b, pkg_b, tot_b) = bundle_standalone_executable(&rt, &output, &out_exe)?;
                println!("Bundled standalone executable -> {}", out_exe.display());
                println!("  Executable code:  {} B ({:.2} MiB)", code_b, code_b as f64 / 1048576.0);
                println!("  Embedded .latent: {} B ({:.2} MiB)", pkg_b, pkg_b as f64 / 1048576.0);
                println!("  Total binary:     {} B ({:.2} MiB)", tot_b, tot_b as f64 / 1048576.0);
            }
        }
    }
    Ok(())
}
