//! Phase 15 Live Benchmark & Verification Runner — Single-Worker Confidential Execution:
//! 1. Loads REAL unmodified pretrained `state-spaces/mamba-130m-hf` weights (`model.safetensors`, 24L, 0 softmax!)
//! 2. Benchmarks all 4 homomorphic matrix multiplication algorithms on REAL Mamba-130M Layer-0 `in_proj` weights:
//!    - Naive Halevi-Shoup Diagonal (`O(d)` rotations)
//!    - BSGS Halevi-Shoup (`O(sqrt(d))` rotations)
//!    - Zero-Rotation Coefficient-Encoded Packed (Cheetah/BumbleBee — `0` rotations, `0` Galois keys!)
//!    - Static Low-Rank SVD (`r = d/2`, zero retraining) + Zero-Rotation Coeff-MatMul
//! 3. Executes REAL single-worker 0-round encrypted Mamba-130M SSM block (`N=8192, 4 limbs, >128b PQ`, 0 MPC peers, 0 softmax!)
//! 4. Runs live GPU-accelerated FHE compute shaders on Vulkan (`wgpu 30` -> Mesa llvmpipe 1.4):
//!    - Batched 4-Limb RNS Negacyclic NTT (`N=4096`)
//!    - GPU-Resident Zero-Rotation Coeff-MatMul (`8` tiles × `4` limbs)
//!    - GPU RNS Key-Switching Gadget MAC (`12` digits × `4` limbs)
//! 5. Compiles the 6-model Single-Worker FHE Circuit Portfolio (Decision, Embedding, RWKV, Mamba, Transformers)
//! 6. Verifies live HTTP API endpoints `POST /v1/fhe/compile` and `POST /v1/fhe/eval`
//! 7. Writes `results/phase15_runs/phase15_single_worker_fhe.json`!

use anyhow::{Context, Result};
use latent0_gpu::phase15_gpu_fhe::{GpuFheKernelBench, run_phase15_gpu_fhe_suite};
use latent0_pkshard::phase15_circuit_compiler::{EncryptedCircuitPlan, compile_phase15_portfolio};
use latent0_pkshard::phase15_compiler_baking::{
    CompilerBakingBenchRow, benchmark_compiler_baking_on_real_weights,
};
use latent0_pkshard::phase15_single_worker_fhe::{
    HomomorphicMatMulBenchRow, SingleWorkerMambaFheProof, benchmark_four_homomorphic_matmuls,
    run_real_mamba130m_single_worker_fhe_proof,
};
use latent0_universal::http_platform::{PlatformGatewayState, build_platform_router};
use latent0_universal::media_jobs::{AsyncJobManager, EncryptedMediaStore};
use safetensors::SafeTensors;
use serde::Serialize;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Serialize)]
struct Phase15MasterReport {
    phase: String,
    host_arch: String,
    host_os: String,
    real_mamba_checkpoint_loaded: bool,
    mamba_checkpoint_tensors: usize,
    four_homomorphic_matmuls_on_real_mamba_weights: Vec<HomomorphicMatMulBenchRow>,
    compiler_baked_shard_benchmarks: Vec<CompilerBakingBenchRow>,
    real_mamba130m_single_worker_fhe_proof: SingleWorkerMambaFheProof,
    live_gpu_fhe_kernels_vulkan: Vec<GpuFheKernelBench>,
    compiled_circuit_portfolio_8gb_gpu: Vec<EncryptedCircuitPlan>,
    compiled_circuit_portfolio_4gb_gpu: Vec<EncryptedCircuitPlan>,
    live_api_fhe_compile_ok: bool,
    live_api_fhe_eval_ok: bool,
    live_api_fhe_eval_max_err: f64,
}

fn load_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let bytes = t.data();
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== Latent0 Phase 15 — Single-Worker Confidential Execution Benchmark ===");

    // 1. Load REAL unmodified pretrained state-spaces/mamba-130m-hf weights!
    let mamba_dir = latent0_universal::resolve_model_dir("state-spaces/mamba-130m-hf")?;
    let st_path = mamba_dir.join("model.safetensors");
    let raw = std::fs::read(&st_path).with_context(|| format!("reading {}", st_path.display()))?;
    let st = SafeTensors::deserialize(&raw)?;
    let tensor_count = st.names().len();
    println!("Loaded REAL pretrained state-spaces/mamba-130m-hf ({tensor_count} tensors)");

    // Extract real 64x64 top-left block from Layer 0 in_proj [3072, 768], conv1d [1536, 1, 4], A_log [1536, 16], D [1536]
    let d = 64usize;
    let in_proj = load_f32_tensor(&st, "backbone.layers.0.mixer.in_proj.weight")?; // [3072, 768]
    let conv1d = load_f32_tensor(&st, "backbone.layers.0.mixer.conv1d.weight")?;   // [1536, 1, 4]
    let a_log = load_f32_tensor(&st, "backbone.layers.0.mixer.A_log")?;            // [1536, 16]
    let d_skip_full = load_f32_tensor(&st, "backbone.layers.0.mixer.D")?;          // [1536]

    let mut w_64 = vec![0.0f64; d * d];
    for r in 0..d {
        for c in 0..d {
            w_64[r * d + c] = in_proj[r * 768 + c] as f64;
        }
    }
    let mut w_768 = vec![0.0f64; 768 * 768];
    for r in 0..768 {
        for c in 0..768 {
            w_768[r * 768 + c] = in_proj[r * 768 + c] as f64;
        }
    }
    let w_conv: Vec<f64> = (0..d).map(|r| conv1d[r * 4 + 3] as f64).collect();
    let a_bar: Vec<f64> = (0..d).map(|r| (-0.05 * (a_log[r * 16] as f64).exp()).exp()).collect();
    let d_skip: Vec<f64> = (0..d).map(|r| d_skip_full[r] as f64).collect();
    let x_64: Vec<f64> = (0..d).map(|i| (i as f64 * 0.19).sin() * 0.6).collect();

    // 2. Benchmark ALL 4 homomorphic matrix multiplication algorithms on real Mamba weights!
    let matmul_rows = benchmark_four_homomorphic_matmuls(&w_64, &x_64)?;
    println!("--- 4 Homomorphic MatMul Techniques (REAL Mamba-130M Layer-0 weights, 64x64) ---");
    for r in &matmul_rows {
        println!(
            "  {} | rots={} keys={} muls={} | {:.2} ms | cos={:.6} err={:.2e}",
            r.technique, r.galois_rotations, r.galois_keys_needed, r.pt_ct_muls, r.latency_ms, r.cosine_vs_fp64, r.max_abs_err
        );
    }

    // 2b. Benchmark Compiler-Baked Shards (Pre-NTT + Shoup + Folded + Bytecode) vs Unbaked Runtime!
    let baking_rows = benchmark_compiler_baking_on_real_weights(&w_64, &w_768)?;
    println!("--- Phase 15B: Compiler-Baked FHE Shards vs Unbaked Runtime (REAL Mamba-130M) ---");
    for b in &baking_rows {
        println!(
            "  {} | tiles={} | unbaked={:.2}ms baked+rescale={:.2}ms ({:.2}x) baked_ptct={:.2}ms ({:.2}x) | shard={:.2}MB bit_exact={}",
            b.workload, b.num_tiles, b.unbaked_runtime_ms, b.baked_shoup_with_rescale_ms,
            b.speedup_end_to_end_x, b.baked_shoup_ptct_only_ms, b.speedup_ptct_kernel_x,
            b.baked_shard_mb, b.bit_exact_vs_unbaked
        );
        assert!(b.bit_exact_vs_unbaked, "compiler-baked shard MUST be bit-exact vs unbaked!");
    }

    // 3. Real Single-Worker Encrypted Mamba-130M SSM Block Proof (0 MPC peers, 0 softmax, >128b PQ!)
    let mamba_proof = run_real_mamba130m_single_worker_fhe_proof(&w_64, &w_conv, &a_bar, &d_skip, d, true)?;
    println!(
        "REAL Mamba-130M Single-Worker FHE Block: workers={} mpc_rounds={} softmax={} eval={:.2}ms cos={:.6} err={:.2e} PQ_bits={:.1}",
        mamba_proof.workers_required,
        mamba_proof.mpc_rounds,
        mamba_proof.softmax_ops_used,
        mamba_proof.eval_ms_single_worker,
        mamba_proof.cosine_vs_fp64_mamba,
        mamba_proof.max_abs_err,
        mamba_proof.security_estimate.quantum_core_svp_bits
    );

    // 4. Live GPU-Accelerated FHE Kernels on Vulkan (Batched 4-Limb RNS NTT, Zero-Rot Coeff-MatMul, Key-Switch MAC)
    let gpu_fhe = run_phase15_gpu_fhe_suite()?;
    println!("--- Live GPU-Accelerated FHE Kernels (wgpu Vulkan) ---");
    for g in &gpu_fhe {
        println!(
            "  {} (N={}, L={}) | cpu={:.2}ms gpu={:.2}ms bit_exact={}",
            g.kernel_name, g.ring_degree_n, g.rns_limbs, g.cpu_ref_ms, g.gpu_exec_ms, g.bit_exact
        );
        assert!(g.bit_exact);
    }

    // 5. Compiled Model Circuit Portfolio (8 GB and 4 GB consumer GPUs)
    let portfolio_8gb = compile_phase15_portfolio(8192);
    let portfolio_4gb = compile_phase15_portfolio(4096);
    println!("--- Model-Specific Encrypted Circuit Compiler (8 GB Consumer GPU) ---");
    for c in &portfolio_8gb {
        println!(
            "  {:46} | depth/L={:2} tot={:3} boots={:2} | vram={:6.0}MB | gpu_est={:6.1}ms | {:?}",
            c.model_id, c.total_mult_depth_per_layer, c.total_circuit_mult_depth,
            c.bootstraps_required_full_model, c.single_worker_vram_mb, c.est_single_worker_gpu_ms_per_pass,
            c.recommended_backend
        );
    }

    // 6. Live HTTP API verification of POST /v1/fhe/compile and POST /v1/fhe/eval
    let state = Arc::new(PlatformGatewayState {
        catalog: PlatformGatewayState::default_catalog(),
        embeddings: None,
        tts: None,
        asr: None,
        image_gen: None,
        laya: None,
        media_store: Mutex::new(EncryptedMediaStore::new([0x77u8; 32], [0x88u8; 32], None)?),
        jobs: AsyncJobManager::new(),
    });
    let app = build_platform_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let c_body = serde_json::to_vec(&serde_json::json!({ "consumer_vram_mb": 8192 }))?;
    let (st_c, b_c) = raw_http(addr, "POST", "/v1/fhe/compile", &c_body).await?;
    let v_c: serde_json::Value = serde_json::from_slice(&b_c)?;
    let live_api_fhe_compile_ok = st_c == 200 && v_c["circuits"].as_array().map(|a| a.len() == 6).unwrap_or(false);

    let e_body = serde_json::to_vec(&serde_json::json!({ "input": x_64[..16].to_vec() }))?;
    let (st_e, b_e) = raw_http(addr, "POST", "/v1/fhe/eval", &e_body).await?;
    let v_e: serde_json::Value = serde_json::from_slice(&b_e)?;
    let live_api_fhe_eval_max_err = v_e["max_abs_err"].as_f64().unwrap_or(999.0);
    let live_api_fhe_eval_ok = st_e == 200
        && v_e["workers_required"].as_u64() == Some(1)
        && v_e["mpc_rounds"].as_u64() == Some(0)
        && live_api_fhe_eval_max_err < 1e-3;
    assert!(live_api_fhe_compile_ok && live_api_fhe_eval_ok);

    let report = Phase15MasterReport {
        phase: "Phase 15 — Single-Worker Confidential Execution".into(),
        host_arch: std::env::consts::ARCH.into(),
        host_os: std::env::consts::OS.into(),
        real_mamba_checkpoint_loaded: true,
        mamba_checkpoint_tensors: tensor_count,
        four_homomorphic_matmuls_on_real_mamba_weights: matmul_rows,
        compiler_baked_shard_benchmarks: baking_rows,
        real_mamba130m_single_worker_fhe_proof: mamba_proof,
        live_gpu_fhe_kernels_vulkan: gpu_fhe,
        compiled_circuit_portfolio_8gb_gpu: portfolio_8gb,
        compiled_circuit_portfolio_4gb_gpu: portfolio_4gb,
        live_api_fhe_compile_ok,
        live_api_fhe_eval_ok,
        live_api_fhe_eval_max_err,
    };

    let out_dir = Path::new("results/phase15_runs");
    std::fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("phase15_single_worker_fhe.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

async fn raw_http(addr: std::net::SocketAddr, method: &str, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut s = tokio::net::TcpStream::connect(addr).await?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(req.as_bytes()).await?;
    s.write_all(body).await?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await?;
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&buf[..split]);
    let status: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse()?;
    Ok((status, buf[split + 4..].to_vec()))
}
