//! Track O Forensics Binary (`phase9-forensics`):
//! Reproduces Phase 5 measurements live on compiled shards, reconciles Phase 4 1,064 MB vs 447.7 MB
//! vs Phase 5 41.75 MB / 49.67 MB, and emits the full communication waterfall & compiler cost model
//! to `results/phase9_runs/track_o_forensics.json`.

use anyhow::Result;
use latent0_pkshard::artifact::CompiledShard;
use latent0_pkshard::crypto_graph::{
    CryptoGraphConfig, PartyPreprocessV5, profile_layer_phase5,
};
use latent0_pkshard::forensics::{
    CompilerCostEstimate, build_forensic_waterfall, reconcile_qwen7b_baselines,
};
use latent0_pkshard::mpc2p::ProtectedKvCache;
use latent0_pkshard::p2p::{LinkMetrics, TcpPeerChannel};
use latent0_pkshard::profiler::{OperatorCostDb, ProfilingPeerChannel};
use latent0_pkshard::quant::f64_to_z64;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;

fn load_shards(dir: &Path) -> Result<Vec<Arc<CompiledShard>>> {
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

fn live_reproduce_phase5_135m(shards: &[Arc<CompiledShard>], seq_len: usize) -> Result<latent0_pkshard::profiler::ExecutionProfile> {
    let arch = shards[0].header.model_arch.clone();
    let d = arch.hidden_size;
    let kv_dim = arch.kv_dim();
    let mut rng = ChaCha20Rng::seed_from_u64(4242);
    let mut h0 = Vec::with_capacity(d);
    let mut h1 = Vec::with_capacity(d);
    for i in 0..d {
        let q = f64_to_z64(((i as f64) * 0.13).sin() * 0.8);
        let r = rng.next_u64();
        h0.push(r);
        h1.push(q.wrapping_sub(r));
    }
    let build_kv = |n_layers: usize, seed: u64| -> (ProtectedKvCache, ProtectedKvCache) {
        let mut r = ChaCha20Rng::seed_from_u64(seed);
        let mut kv0 = ProtectedKvCache::new(n_layers, arch.num_key_value_heads, arch.head_dim);
        let mut kv1 = ProtectedKvCache::new(n_layers, arch.num_key_value_heads, arch.head_dim);
        for l in 0..n_layers {
            for p in 0..seq_len.saturating_sub(1) {
                let mut k0 = Vec::with_capacity(kv_dim);
                let mut k1 = Vec::with_capacity(kv_dim);
                let mut v0 = Vec::with_capacity(kv_dim);
                let mut v1 = Vec::with_capacity(kv_dim);
                for j in 0..kv_dim {
                    let kv = f64_to_z64((((l + p + j) as f64) * 0.07).sin() * 0.5);
                    let rk = r.next_u64();
                    k0.push(rk);
                    k1.push(kv.wrapping_sub(rk));
                    let vv = f64_to_z64((((l + p + j) as f64) * 0.11).cos() * 0.5);
                    let rv = r.next_u64();
                    v0.push(rv);
                    v1.push(vv.wrapping_sub(rv));
                }
                kv0.append(l, k0, v0);
                kv1.append(l, k1, v1);
            }
            kv0.commit(seq_len.saturating_sub(1));
            kv1.commit(seq_len.saturating_sub(1));
        }
        (kv0, kv1)
    };

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?.to_string();
    let m0 = Arc::new(LinkMetrics::default());
    let m1 = Arc::new(LinkMetrics::default());
    let c0 = Arc::new(AtomicBool::new(false));
    let c1 = Arc::new(AtomicBool::new(false));
    let m1c = m1.clone();
    let c1c = c1.clone();
    let h = thread::spawn(move || TcpPeerChannel::accept_from(&listener, 1, 0, m1c, c1c));
    let mut ch0 = TcpPeerChannel::connect_to(&addr, 0, 0, m0, c0)?;
    let mut ch1 = h.join().unwrap()?;

    let cfg = CryptoGraphConfig::compile_for_shard(&shards[0]);
    let (mut prep0, mut prep1, _dealer) = PartyPreprocessV5::pair_from_dealer([0x99u8; 32]);
    let mut kvs0 = Vec::new();
    let mut kvs1 = Vec::new();
    for (si, sh) in shards.iter().enumerate() {
        let (a, b) = build_kv(sh.layers.len(), 700 + si as u64);
        kvs0.push(a);
        kvs1.push(b);
    }
    let sh0: Vec<Arc<CompiledShard>> = shards.to_vec();
    let sh1: Vec<Arc<CompiledShard>> = shards.to_vec();
    let cfg1 = cfg.clone();
    let t1 = thread::spawn(move || -> Result<()> {
        let mut p1 = ProfilingPeerChannel::new(&mut ch1);
        let mut cur = h1;
        for (si, sh) in sh1.iter().enumerate() {
            for (li, layer) in sh.layers.iter().enumerate() {
                cur = profile_layer_phase5(
                    1, &sh.header.model_arch, layer, li, &cur, seq_len - 1, &cfg1, &mut kvs1[si], &mut prep1, &mut p1,
                )?;
            }
        }
        Ok(())
    });
    let mut p0 = ProfilingPeerChannel::new(&mut ch0);
    let mut cur = h0;
    for (si, sh) in sh0.iter().enumerate() {
        for (li, layer) in sh.layers.iter().enumerate() {
            cur = profile_layer_phase5(
                0, &sh.header.model_arch, layer, li, &cur, seq_len - 1, &cfg, &mut kvs0[si], &mut prep0, &mut p0,
            )?;
        }
    }
    t1.join().unwrap()?;
    Ok(p0.state.finalize("SmolLM2-135M-live-repro", "phase5_compiled", seq_len, arch.num_hidden_layers, 0))
}

fn main() -> Result<()> {
    let out_dir = Path::new("results/phase9_runs");
    std::fs::create_dir_all(out_dir)?;

    // 1. Live reproduction on SmolLM2-135M compiled shards (confirms Phase 5 baseline!)
    let s135 = load_shards(Path::new(".latent0-shards/smollm2-135m-2s"))?;
    let s7b = load_shards(Path::new(".latent0-shards/qwen25-7b-4s"))?;
    let live_135m = live_reproduce_phase5_135m(&s135, 16)?;
    eprintln!(
        "[Track O Live Repro] SmolLM2-135M (seq=16, 30L): rounds={} wire={:.2} MB (both dirs) wall={:.1} ms",
        live_135m.total_sequential_rounds,
        live_135m.total_wire_bytes_both_dirs as f64 / 1e6,
        live_135m.total_wall_us as f64 / 1e3
    );

    // 2. Load full operator_cost_db.json and produce exact waterfalls for 135M & 7B
    let db: OperatorCostDb = serde_json::from_str(&std::fs::read_to_string(
        "results/phase5_runs/operator_cost_db.json",
    )?)?;
    let p5_135 = db.profiles.iter().find(|p| p.model_name == "SmolLM2-135M" && p.protocol_version == "phase5_compiled").unwrap();
    let p5_7b = db.profiles.iter().find(|p| p.model_name == "Qwen2.5-7B" && p.protocol_version == "phase5_compiled").unwrap();

    let wf_135 = build_forensic_waterfall(p5_135, &s135[0].header.model_arch, 2);
    let wf_7b = build_forensic_waterfall(p5_7b, &s7b[0].header.model_arch, 4);
    let recon = reconcile_qwen7b_baselines();

    eprintln!("=== Track O Pareto Analysis (Qwen2.5-7B, seq=16, 49.67 MB / 732 rds) ===");
    eprintln!("  Theoretical handoff floor (4x2 shards): {:.1} KiB -> Phase 5 overhead = {:.1}x",
        wf_7b.theoretical_handoff_floor_bytes as f64 / 1024.0, wf_7b.overhead_vs_handoff_floor_x);
    eprintln!("  50% wire: {:?}", wf_7b.pareto.operators_for_50pct_wire);
    eprintln!("  80% wire: {:?}", wf_7b.pareto.operators_for_80pct_wire);
    eprintln!("  95% wire: {:?}", wf_7b.pareto.operators_for_95pct_wire);
    eprintln!("  50% rds:  {:?}", wf_7b.pareto.operators_for_50pct_rounds);
    eprintln!("  80% rds:  {:?}", wf_7b.pareto.operators_for_80pct_rounds);
    eprintln!("  95% rds:  {:?}", wf_7b.pareto.operators_for_95pct_rounds);

    // 3. Machine-readable Compiler Cost Model projections across candidate Phase 9 architectures
    let cost_models = vec![
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase4_baseline", 16, 536_025_664, 207_141_920, 4252, 40_000_000, 6_000_000, 4074.0),
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase5_compiled", 16, 49_672_864, 1_705_322_050, 732, 3_500_000, 560_000, 11828.0),
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase9_compact_exact_z128_aby2kv", 16, 10_400_000, 260_000_000, 448, 2_100_000, 560_000, 1450.0),
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase9_crypto_friendly_poly_quadattn_constnorm", 16, 4_250_000, 12_000_000, 84, 1_590_000, 0, 520.0),
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase9_rss3p_crypto_friendly_zero_dealer", 16, 2_125_000, 0, 84, 1_590_000, 0, 490.0),
        CompilerCostEstimate::estimate_for_link("Qwen2.5-7B", "phase9_metro_island_0_2ms_plus_geo_handoff", 16, 172_032, 12_000_000, 4, 1_590_000, 0, 560.0),
    ];

    let out = serde_json::json!({
        "live_reproduction_135m_seq16": live_135m,
        "qwen7b_reconciliation": recon,
        "waterfall_smollm2_135m_seq16": wf_135,
        "waterfall_qwen25_7b_seq16": wf_7b,
        "compiler_cost_model_projections": cost_models,
    });
    let out_path = out_dir.join("track_o_forensics.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&out)?)?;
    eprintln!("Wrote {}", out_path.display());
    Ok(())
}
