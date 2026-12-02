//! CLI glue for Experiment 4 (distributed CKKS): partitioned encrypt / coordinated
//! process / decrypt, and the reproducible distributed benchmark.

use anyhow::{Result, ensure};
use crate::dist::{self, Coordinator, MAGIC_PIN, MAGIC_POUT, Manifest, MatrixId, PartitionInfo, PartitionedInput};
use crate::engine::Client;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn magic_is(p: &Path, m: &[u8; 8]) -> bool {
    let mut b = [0u8; 8];
    std::fs::File::open(p).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).map(|_| &b == m).unwrap_or(false)
}
pub fn is_partitioned(p: &Path) -> bool {
    magic_is(p, MAGIC_PIN)
}
pub fn is_distributed_output(p: &Path) -> bool {
    magic_is(p, MAGIC_POUT)
}

fn human(b: u64) -> String {
    super::human(b)
}

/// All-token client vectors: RMS-normalised (no gain) embeddings of every prompt token.
pub fn token_vectors(public: &latent0::model::PublicModel, text: &str) -> Result<Vec<Vec<f64>>> {
    let ids = public.tokenize(text)?;
    let e = public.embed_ids(&ids)?.to_vec2::<f32>()?;
    let eps = public.transformer.cfg.rms_norm_eps;
    Ok(e.into_iter()
        .map(|r| {
            let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / r.len() as f64 + eps).sqrt();
            r.into_iter().map(|v| v as f64 / rms).collect()
        })
        .collect())
}

pub fn plain_matvec(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum()).collect()
}

fn partitions_info(rows: usize, ranges: &[(usize, usize)], parts: &[dist::RawBatch]) -> Vec<PartitionInfo> {
    ranges
        .iter()
        .zip(parts)
        .enumerate()
        .map(|(i, (&r, b))| PartitionInfo { id: i, cols: r, ciphertexts: b.iter().map(|v| v.len()).sum(), galois_elements: dist::galois_for(rows, r) })
        .collect()
}

/// `encrypt --workers P`: last-token vector of the prompt, P independently encrypted partitions.
pub fn encrypt(text: Option<String>, out: &Path, p: usize) -> Result<()> {
    let text = match text {
        Some(t) => t,
        None => {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)?;
            s.trim_end_matches(['\n', '\r']).to_string()
        }
    };
    println!("Latent0 Encrypt (CKKS, distributed: {p} partitions)\n");
    let public = latent0::model::load_public_model(&crate::model_id())?;
    let (x, ntok) = super::client_vector(&public, &text)?;
    let id = MatrixId::q_proj0();
    let (w, rows, cols) = dist::matrix(&public, &id)?;
    let (seed, created) = super::load_or_create_seed(&super::secret_path())?;
    if created {
        println!("Generated CKKS secret key seed: {} (mode 0600)", super::secret_path().display());
    }
    let mut client = Client::new(seed);
    let t = Instant::now();
    let pin = dist::encrypt_partitioned(&mut client, &[x], p)?;
    let enc_s = t.elapsed().as_secs_f64();
    let mut elements = std::collections::BTreeSet::new();
    for &r in &pin.ranges {
        elements.extend(dist::galois_for(rows, r));
    }
    let t = Instant::now();
    let keys = client.rotation_keys(&elements.into_iter().collect::<Vec<_>>())?;
    let key_s = t.elapsed().as_secs_f64();
    let m = Manifest {
        format: "latent0-ckks-partitioned/1".into(),
        kind: "partitioned-input".into(),
        model_id: public.model_id.clone(),
        matrix: id,
        rows,
        cols,
        log_budget: dist::log_budget(&w),
        request_id: pin.request_id.clone(),
        workers: p,
        ckks: dist::ckks_params_json(),
        partitions: partitions_info(rows, &pin.ranges, &pin.parts),
        dependencies: vec![
            "y = Σ_i W[:, C_i] · x[C_i]: partition i -> one encrypted partial product (only Enc(x[C_i]) needed)".into(),
            "reduce: homomorphic sum of all encrypted partials (ciphertext additions, no key)".into(),
        ],
    };
    let ct_bytes: usize = pin.parts.iter().flatten().flatten().map(|c| c.1.len()).sum();
    let kb: usize = keys.iter().map(|k| k.1.len()).sum();
    let size = dist::write_payload(out, MAGIC_PIN, &m, &pin.parts, &keys)?;
    println!("Input tokens: {ntok} (last token's normalised embedding, 576 values)");
    for pi in &m.partitions {
        println!("  partition {}: columns {}..{} -> {} independent ciphertext(s), {} rotation keys", pi.id, pi.cols.0, pi.cols.1, pi.ciphertexts, pi.galois_elements.len());
    }
    println!("Ciphertexts: {} | public rotation keys: {} = {}", human(ct_bytes as u64), keys.len(), human(kb as u64));
    println!("Encrypt: {:.0} ms | key generation: {:.0} ms", enc_s * 1e3, key_s * 1e3);
    println!("Manifest contains no tokens/embeddings (layout + ids only). Payload: {}\n\nWritten: {}", human(size), out.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn process(input: &Path, output: &Path, spawn: Option<usize>, external: usize, latency_ms: u64, redundant: bool, threads: usize, transcript: Option<PathBuf>) -> Result<()> {
    println!("Latent0 Processor (CKKS, distributed)\n");
    let (m, parts, keys) = dist::read_payload(input, MAGIC_PIN)?;
    ensure!(m.kind == "partitioned-input", "not a partitioned input");
    ensure!(parts.len() == m.partitions.len(), "payload is missing partitions ({} of {})", parts.len(), m.partitions.len());
    for (pi, b) in m.partitions.iter().zip(&parts) {
        ensure!(b.iter().map(|v| v.len()).sum::<usize>() == pi.ciphertexts, "partition {} is incomplete", pi.id);
    }
    let coord = Coordinator::start(&dist::default_socket(), Duration::from_millis(latency_ms), Duration::from_secs(600), transcript)?;
    coord.add_keys(&keys);
    let n = if external > 0 {
        println!("Coordinator listening on {} — waiting for {external} external workers (`./latent0 worker --id ID --local`)...", coord.socket.display());
        external
    } else {
        let n = spawn.unwrap_or(m.workers).max(1);
        coord.spawn_local(n, threads, &HashMap::new(), 3000)?;
        n
    };
    let ws = coord.wait_for_workers(n, Duration::from_secs(300))?;
    println!("Workers: {} (secret key available to workers: no)", ws.join(", "));
    let pin = PartitionedInput { request_id: m.request_id.clone(), ranges: m.partitions.iter().map(|p| p.cols).collect(), parts };
    let (out, rep) = dist::distributed_matvec(&coord, &m.matrix, m.rows, m.log_budget, &pin, redundant)?;
    let om = Manifest { kind: "distributed-output".into(), partitions: vec![], ..m.clone() };
    let size = dist::write_payload(output, MAGIC_POUT, &om, &[out], &[])?;
    let stats = coord.stats();
    println!("\nPartitions: {} | redundant execution: {}", rep.partitions, redundant);
    for (w, s) in &stats {
        let parts: Vec<String> = s.partitions_received.values().map(|v| format!("{v:?}")).collect();
        println!(
            "  {w}: jobs {} | partitions received {} of {} | compute {:.0} ms (encode {:.0} ms) | in {} out {} | peak RSS {}",
            s.jobs, parts.join(" "), rep.partitions, s.compute_s * 1e3, s.encode_s * 1e3, human(s.bytes_to_worker), human(s.bytes_from_worker), human(s.peak_rss_bytes)
        );
    }
    for i in coord.incidents() {
        println!("  INCIDENT {} on {} (job {}): detected={} {}", i.kind, i.worker, i.job_id, i.detected, i.detail);
    }
    println!("\nPartial products: {:.0} ms wall | reduce: {:.0} ms | total: {:.0} ms", rep.partial_wall_s * 1e3, rep.reduce_wall_s * 1e3, rep.wall_s * 1e3);
    println!("Plaintext×ciphertext products: {} | rotations: {} | ciphertext additions: {}", rep.plaintext_ct_products, rep.rotations, rep.ciphertext_additions);
    println!("\nInput: {} | Output: {} ({})\n\nComplete.", input.display(), output.display(), human(size));
    coord.shutdown()?;
    Ok(())
}

pub fn decrypt(input: &Path, output: Option<PathBuf>, reference: Option<String>) -> Result<()> {
    println!("Latent0 Decrypt (CKKS, distributed result)\n");
    let (m, outs, _) = dist::read_payload(input, MAGIC_POUT)?;
    let (seed, _) = super::load_or_create_seed(&super::secret_path())?;
    let mut client = Client::new(seed);
    let y = dist::decrypt_batch(&mut client, &outs[0], m.rows)?.remove(0);
    println!("Recovered y = W_q·diag(g)·x ({} values, sum of {} encrypted partial products)", y.len(), m.workers);
    println!("First 8: {:?}", y.iter().take(8).map(|v| format!("{v:.5}")).collect::<Vec<_>>());
    if let Some(text) = reference {
        let public = latent0::model::load_public_model(&crate::model_id())?;
        let (x, _) = super::client_vector(&public, &text)?;
        let (w, rows, cols) = dist::matrix(&public, &m.matrix)?;
        let want = plain_matvec(&w, rows, cols, &x);
        let err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("Max |y - plaintext| = {err:.3e}");
    }
    if let Some(o) = output {
        std::fs::write(&o, y.iter().map(|v| format!("{v}\n")).collect::<String>())?;
        println!("Written: {}", o.display());
    }
    Ok(())
}

// ------------------------------------------------------------------ benchmark

#[derive(Serialize, Clone)]
struct Run {
    workers: usize,
    latency_ms: u64,
    prompt: String,
    tokens: usize,
    cold: bool,
    client_encrypt_s: f64,
    client_decrypt_s: f64,
    wall_s: f64,
    partial_wall_s: f64,
    reduce_wall_s: f64,
    critical_path_compute_s: f64,
    sum_worker_compute_s: f64,
    ciphertext_bytes_in: u64,
    ipc_bytes_to_workers: u64,
    ipc_bytes_from_workers: u64,
    plaintext_ct_products: usize,
    rotations: usize,
    ciphertext_additions: usize,
    max_abs_err_vs_plaintext: f64,
    max_abs_err_vs_1_worker: f64,
}

#[derive(Serialize)]
struct Config {
    workers: usize,
    threads_per_worker: usize,
    rotation_keys: usize,
    rotation_key_bytes: u64,
    keys_per_worker: Vec<usize>,
    peak_rss_per_worker: Vec<u64>,
    total_worker_rss: u64,
    max_partitions_received_by_one_worker: usize,
}

pub fn benchmark(workers: &[usize], latencies: &[u64], threads: usize, out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let public = latent0::model::load_public_model(&crate::model_id())?;
    let id = MatrixId::q_proj0();
    let (w, rows, cols) = dist::matrix(&public, &id)?;
    let budget = dist::log_budget(&w);
    let prompts: Vec<(String, Vec<Vec<f64>>)> =
        latent0::benchmark::PROMPTS.iter().map(|(n, t)| Ok((n.to_string(), token_vectors(&public, t)?))).collect::<Result<_>>()?;
    let mut seed = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
    let mut client = Client::new(seed);
    let mut runs: Vec<Run> = Vec::new();
    let mut configs = Vec::new();
    let mut one_worker: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    let plain: HashMap<String, Vec<Vec<f64>>> =
        prompts.iter().map(|(n, xs)| (n.clone(), xs.iter().map(|x| plain_matvec(&w, rows, cols, x)).collect())).collect();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    for &p in workers {
        let mut elements = std::collections::BTreeSet::new();
        for r in dist::partition_ranges(cols, p) {
            elements.extend(dist::galois_for(rows, r));
        }
        let keys = client.rotation_keys(&elements.iter().cloned().collect::<Vec<_>>())?;
        let kb: u64 = keys.iter().map(|k| k.1.len() as u64).sum();
        for &lat in latencies {
            let sock = std::env::temp_dir().join(format!("latent0-bench-{}-{p}-{lat}.sock", std::process::id()));
            let coord = Coordinator::start(&sock, Duration::from_millis(lat), Duration::from_secs(600), None)?;
            coord.add_keys(&keys);
            coord.spawn_local(p, threads, &HashMap::new(), 3000)?;
            coord.wait_for_workers(p, Duration::from_secs(120))?;
            let sweep: Vec<&(String, Vec<Vec<f64>>)> = if lat == 0 { prompts.iter().collect() } else { prompts.iter().filter(|x| x.0 == "short").collect() };
            let mut first = true;
            for (name, xs) in sweep {
                // run twice: cold (workers encode their matrix slice) and warm (cached)
                for cold in [true, false] {
                    if !first && cold {
                        continue;
                    }
                    let t = Instant::now();
                    let pin = dist::encrypt_partitioned(&mut client, xs, p)?;
                    let enc = t.elapsed().as_secs_f64();
                    let ct_in: u64 = pin.parts.iter().flatten().flatten().map(|c| c.1.len() as u64).sum();
                    let (out, rep) = dist::distributed_matvec(&coord, &id, rows, budget, &pin, false)?;
                    let t = Instant::now();
                    let ys = dist::decrypt_batch(&mut client, &out, rows)?;
                    let dec = t.elapsed().as_secs_f64();
                    let err_plain = ys.iter().zip(&plain[name]).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0, f64::max);
                    if p == 1 && lat == 0 && !cold {
                        one_worker.insert(name.clone(), ys.clone());
                    }
                    let err_one = one_worker
                        .get(name)
                        .map(|o| ys.iter().zip(o).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0, f64::max))
                        .unwrap_or(f64::NAN);
                    let r = Run {
                        workers: p,
                        latency_ms: lat,
                        prompt: name.clone(),
                        tokens: xs.len(),
                        cold,
                        client_encrypt_s: enc,
                        client_decrypt_s: dec,
                        wall_s: rep.wall_s,
                        partial_wall_s: rep.partial_wall_s,
                        reduce_wall_s: rep.reduce_wall_s,
                        critical_path_compute_s: rep.max_worker_compute_s + rep.reduce_compute_s,
                        sum_worker_compute_s: rep.sum_worker_compute_s + rep.reduce_compute_s,
                        ciphertext_bytes_in: ct_in,
                        ipc_bytes_to_workers: rep.bytes_to_workers,
                        ipc_bytes_from_workers: rep.bytes_from_workers,
                        plaintext_ct_products: rep.plaintext_ct_products,
                        rotations: rep.rotations,
                        ciphertext_additions: rep.ciphertext_additions,
                        max_abs_err_vs_plaintext: err_plain,
                        max_abs_err_vs_1_worker: err_one,
                    };
                    println!(
                        "W={p:<2} lat={lat:>3}ms {name:<8} tok={:<3} {} wall {:>7.2}s (crit-path compute {:>6.2}s, sum {:>6.2}s) ipc {:>8} err {:.1e}",
                        r.tokens,
                        if cold { "cold" } else { "warm" },
                        r.wall_s,
                        r.critical_path_compute_s,
                        r.sum_worker_compute_s,
                        human(r.ipc_bytes_to_workers + r.ipc_bytes_from_workers),
                        r.max_abs_err_vs_plaintext
                    );
                    runs.push(r);
                    first = false;
                }
            }
            if lat == latencies[0] {
                let st = coord.stats();
                configs.push(Config {
                    workers: p,
                    threads_per_worker: threads,
                    rotation_keys: keys.len(),
                    rotation_key_bytes: kb,
                    keys_per_worker: dist::partition_ranges(cols, p).iter().map(|r| dist::galois_for(rows, *r).len()).collect(),
                    peak_rss_per_worker: st.values().map(|s| s.peak_rss_bytes).collect(),
                    total_worker_rss: st.values().map(|s| s.peak_rss_bytes).sum(),
                    max_partitions_received_by_one_worker: st.values().flat_map(|s| s.partitions_received.values().map(|v| v.len())).max().unwrap_or(0),
                });
            }
            coord.shutdown()?;
        }
    }
    let j = serde_json::json!({"cores": cores, "threads_per_worker": threads, "matrix": "layer-0 q_proj (576x576, gain folded)", "ckks": dist::ckks_params_json(), "configs": configs, "runs": runs});
    std::fs::write(out_dir.join("distributed.json"), serde_json::to_string_pretty(&j)?)?;
    let mut md = format!(
        "# Distributed CKKS benchmark (generated by `latent0-ckks benchmark-distributed`)\n\nReal layer-0 `q_proj` (576×576), every prompt token, column partitions = workers, {threads} rayon thread(s) per worker, {cores} hardware threads on this machine (W > {cores} oversubscribes). Workers run concurrently as separate processes; latency is a simulated one-way delay per message.\n\n## Per configuration\n\n| workers | rotation keys (total) | keys per worker | peak RSS per worker | total worker RSS | max partitions held by one worker |\n|---|---|---|---|---|---|\n"
    );
    for c in &configs {
        md += &format!(
            "| {} | {} ({}) | {:?} | {} | {} | {} of {} |\n",
            c.workers,
            c.rotation_keys,
            human(c.rotation_key_bytes),
            c.keys_per_worker,
            c.peak_rss_per_worker.iter().map(|b| human(*b)).collect::<Vec<_>>().join(", "),
            human(c.total_worker_rss),
            c.max_partitions_received_by_one_worker,
            c.workers
        );
    }
    md += "\n## Runs (warm = matrix slices already encoded by the workers)\n\n| workers | latency | prompt | tokens | cold/warm | wall | critical-path compute | Σ worker compute | speedup vs 1 worker (wall) | client enc / dec | ciphertext in | IPC total | pt×ct products | rotations | ct additions | max err vs plaintext | max err vs 1 worker |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for r in &runs {
        let base = runs.iter().find(|b| b.workers == 1 && b.latency_ms == r.latency_ms && b.prompt == r.prompt && b.cold == r.cold).map(|b| b.wall_s);
        md += &format!(
            "| {} | {} ms | {} | {} | {} | {:.2} s | {:.2} s | {:.2} s | {} | {:.2} / {:.2} s | {} | {} | {} | {} | {} | {:.1e} | {:.1e} |\n",
            r.workers,
            r.latency_ms,
            r.prompt,
            r.tokens,
            if r.cold { "cold" } else { "warm" },
            r.wall_s,
            r.critical_path_compute_s,
            r.sum_worker_compute_s,
            base.map(|b| format!("{:.2}×", b / r.wall_s)).unwrap_or("-".into()),
            r.client_encrypt_s,
            r.client_decrypt_s,
            human(r.ciphertext_bytes_in),
            human(r.ipc_bytes_to_workers + r.ipc_bytes_from_workers),
            r.plaintext_ct_products,
            r.rotations,
            r.ciphertext_additions,
            r.max_abs_err_vs_plaintext,
            r.max_abs_err_vs_1_worker
        );
    }
    std::fs::write(out_dir.join("distributed.md"), md)?;
    println!("Written: {0}/distributed.json, {0}/distributed.md", out_dir.display());
    Ok(())
}

// ------------------------------------------------------------------ secret-sharing benchmark

#[derive(Serialize, Clone)]
struct SsRun {
    parties: usize,
    mac: bool,
    fused: bool,
    latency_ms_one_way: u64,
    prompt: String,
    prompt_tokens: usize,
    generated: usize,
    prefill_s: f64,
    per_token_s: f64,
    rounds_per_token: f64,
    party_compute_per_token_s: f64,
    bytes_per_token: f64,
    top1_agreement: f64,
    top10_overlap: f64,
    max_abs_logit_err: f64,
    plaintext_per_token_s: f64,
    text: String,
}

pub fn benchmark_ss(out_dir: &Path, ngen: usize) -> Result<()> {
    use crate::full::{self, Session};
    std::fs::create_dir_all(out_dir)?;
    let public = latent0::model::load_public_model(&crate::model_id())?;
    let mut runs: Vec<SsRun> = Vec::new();
    let mut grid: Vec<(usize, bool, bool, u64, &str)> = Vec::new();
    for (name, _) in latent0::benchmark::PROMPTS.iter() {
        grid.push((2, true, true, 0, name));
    }
    for p in [3, 5] {
        grid.push((p, true, true, 0, "short"));
    }
    grid.push((2, false, true, 0, "short"));
    grid.push((2, true, false, 0, "short"));
    for lat in [5u64, 10, 25, 50] {
        grid.push((2, true, true, lat, "short"));
        grid.push((2, true, false, lat, "short"));
    }
    for (parties, mac, fused, lat, pname) in grid {
        let text = latent0::benchmark::PROMPTS.iter().find(|p| p.0 == pname).unwrap().1;
        let ids = public.tokenize(text)?;
        let mut s = Session::start_shares(&public, parties, mac, Duration::from_millis(lat), &[], 0)?;
        let fwd = |s: &mut Session, h: Vec<Vec<f64>>, start: usize| if fused { s.forward_fused(h, start) } else { s.forward(h, start) };
        let t = Instant::now();
        let e0 = s.embed(&ids)?;
        let h = fwd(&mut s, e0, 0)?;
        let mut logits = s.lm_head(h.last().unwrap())?;
        let prefill = t.elapsed().as_secs_f64();
        let after_prefill = s.stats.clone();
        let rounds0 = s.stats.round_trips;
        let mut seq = ids.clone();
        let (mut agree, mut overlap, mut maxerr) = (0.0, 0.0, 0f64);
        let mut gen_time = 0.0;
        let mut plain_time = 0.0;
        for step in 0..ngen {
            let tp = Instant::now();
            let base = public.baseline_logits(&seq)?;
            plain_time += tp.elapsed().as_secs_f64();
            let b = base.get(seq.len() - 1)?.to_vec1::<f32>()?;
            let c = full::compare(&public, &b, &logits, seq.len() - 1);
            agree += c.top1_match as u8 as f64;
            overlap += c.top10_overlap;
            maxerr = maxerr.max(c.max_abs_logit_err);
            let next = full::argmax(&logits);
            seq.push(next);
            if step + 1 < ngen {
                let t = Instant::now();
                let e1 = s.embed(&[next])?;
                let h = fwd(&mut s, e1, seq.len() - 1)?;
                logits = s.lm_head(&h[0])?;
                gen_time += t.elapsed().as_secs_f64();
            }
        }
        let gen_steps = (ngen - 1).max(1) as f64;
        let st = s.finish()?;
        let ss = st.secret_sharing.clone().unwrap_or_default();
        let _ = after_prefill;
        let r = SsRun {
            parties,
            mac,
            fused,
            latency_ms_one_way: lat,
            prompt: pname.into(),
            prompt_tokens: ids.len(),
            generated: ngen,
            prefill_s: prefill,
            per_token_s: gen_time / gen_steps,
            rounds_per_token: (st.round_trips - rounds0) as f64 / gen_steps,
            party_compute_per_token_s: ss.party_compute_max_s / (gen_steps + 1.0),
            bytes_per_token: (ss.bytes_up + ss.bytes_down) as f64 / (gen_steps + 1.0),
            top1_agreement: agree / ngen as f64,
            top10_overlap: overlap / ngen as f64,
            max_abs_logit_err: maxerr,
            plaintext_per_token_s: plain_time / ngen as f64,
            text: public.decode(&seq[ids.len()..]),
        };
        println!(
            "parties={} mac={} fused={} lat={:>2}ms {:<8} prefill {:>6.2}s  {:>6.3}s/token ({} rounds/token)  top1 {:.0}%  err {:.1e}  plaintext {:.3}s/token  {:?}",
            r.parties, r.mac, r.fused, r.latency_ms_one_way, r.prompt, r.prefill_s, r.per_token_s, r.rounds_per_token, r.top1_agreement * 100.0, r.max_abs_logit_err, r.plaintext_per_token_s, r.text
        );
        runs.push(r);
    }
    std::fs::write(out_dir.join("ss.json"), serde_json::to_string_pretty(&runs)?)?;
    let mut md = String::from("# Secret-sharing tier benchmark (generated by `latent0-ckks benchmark-ss`)\n\nFull SmolLM2-135M, client-aided additive secret sharing over F_p (p = 2^61-1), parties = separate processes on ONE 4-core/8-thread laptop (i7-7820HQ, 2017). Latency is a simulated one-way delay per message (round trip = 2x). Plaintext column = Candle FP32 full-sequence forward (no KV cache) for reference.\n\n| parties | MAC | fused | one-way latency | prompt | prompt tokens | prefill | per generated token | rounds/token | party compute/token | bytes/token | top-1 agreement | top-10 overlap | max abs logit err | plaintext s/token | generated text |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for r in &runs {
        md += &format!(
            "| {} | {} | {} | {} ms | {} | {} | {:.2} s | {:.3} s | {:.0} | {:.3} s | {} | {:.0}% | {:.0}% | {:.1e} | {:.3} s | {:?} |\n",
            r.parties, r.mac, r.fused, r.latency_ms_one_way, r.prompt, r.prompt_tokens, r.prefill_s, r.per_token_s, r.rounds_per_token, r.party_compute_per_token_s, human(r.bytes_per_token as u64), r.top1_agreement * 100.0, r.top10_overlap * 100.0, r.max_abs_logit_err, r.plaintext_per_token_s, r.text
        );
    }
    std::fs::write(out_dir.join("ss.md"), md)?;
    println!("Written: {0}/ss.json, {0}/ss.md", out_dir.display());
    Ok(())
}

// ------------------------------------------------------------------ speculative decoding

/// Speculative decoding for the latency-bound secret-sharing tier: a small DRAFT model
/// runs locally on the client in plaintext and proposes `k` tokens; the private target
/// model verifies all k positions in ONE batched pass (same number of rounds as a single
/// token). Greedy acceptance => output identical to plain greedy decoding of the target.
#[allow(clippy::too_many_arguments)]
pub fn speculative(text: &str, draft_id: &str, k: usize, ntok: usize, parties: usize, mac: bool, freivalds: bool, threshold: Option<usize>, lat: u64, no_draft: bool) -> Result<()> {
    let public = latent0::model::load_public_model(&crate::model_id())?;
    let draft = if no_draft { None } else { Some(latent0::model::load_public_model(draft_id)?) };
    let r = spec_run(&public, draft.as_ref(), text, k, ntok, parties, threshold, mac, freivalds, lat)?;
    println!(
        "target {} | draft {} | k={k} | parties={parties} mac={mac} one-way latency {lat} ms\nprefill {:.2}s | generated {} tokens = {:.3} s/token | draft acceptance {:.0}% | rounds/token {:.1}\nidentical to plain greedy target decoding: {}\ntext: {:?}",
        crate::model_id(), draft_id, r.prefill_s, r.generated, r.per_token_s, r.acceptance * 100.0, r.rounds_per_token, r.identical_to_greedy, r.text
    );
    Ok(())
}

#[derive(Serialize, Clone, Debug)]
pub struct SpecResult {
    pub model: String,
    pub draft: Option<String>,
    pub k: usize,
    pub parties: usize,
    pub threshold: Option<usize>,
    pub freivalds: bool,
    pub latency_ms_one_way: u64,
    pub prompt_tokens: usize,
    pub generated: usize,
    pub prefill_s: f64,
    pub per_token_s: f64,
    pub tokens_per_s: f64,
    pub rounds_per_token: f64,
    pub acceptance: f64,
    pub identical_to_greedy: bool,
    pub text: String,
}

/// Generation with the secret-sharing tier; `draft = None` => plain greedy decoding.
#[allow(clippy::too_many_arguments)]
pub fn spec_run(
    public: &latent0::model::PublicModel,
    draft: Option<&latent0::model::PublicModel>,
    text: &str,
    k: usize,
    ntok: usize,
    parties: usize,
    threshold: Option<usize>,
    mac: bool,
    freivalds: bool,
    lat: u64,
) -> Result<SpecResult> {
    use crate::full::{self, Session};
    let ids = public.tokenize(text)?;
    let mut s = Session::start_shares_full(public, parties, threshold, mac, freivalds, Duration::from_millis(lat), &[], 0)?;
    // large models run the unfused protocol (no precomputed product matrices on the workers)
    let fused = crate::ss::fused_enabled();
    let fwd = |s: &mut Session, h: Vec<Vec<f64>>, start: usize| if fused { s.forward_fused(h, start) } else { s.forward(h, start) };
    let t0 = Instant::now();
    let e0 = s.embed(&ids)?;
    let h = fwd(&mut s, e0, 0)?;
    let mut last_logits = s.lm_head(h.last().unwrap())?;
    let prefill = t0.elapsed().as_secs_f64();
    let rounds_prefill = s.stats.round_trips;
    let mut seq = ids.clone();
    let mut passes = 0usize;
    let mut proposed = 0;
    let mut accepted_total = 0;
    let t1 = Instant::now();
    let mut draft_s = 0.0f64;
    while seq.len() - ids.len() < ntok {
        // target's next token is known from last_logits
        let next = full::argmax(&last_logits);
        seq.push(next);
        if seq.len() - ids.len() >= ntok {
            break;
        }
        let Some(draft) = draft else {
            let e = s.embed(&[next])?;
            let h = fwd(&mut s, e, seq.len() - 1)?;
            last_logits = s.lm_head(&h[0])?;
            passes += 1;
            continue;
        };
        // draft k tokens after `next` (plaintext, local)
        let td = Instant::now();
        let mut d = seq.clone();
        for _ in 0..k {
            let lg = draft.baseline_logits(&d)?;
            let row = lg.get(d.len() - 1)?.to_vec1::<f32>()?;
            let r64: Vec<f64> = row.iter().map(|v| *v as f64).collect();
            d.push(full::argmax(&r64));
        }
        draft_s += td.elapsed().as_secs_f64();
        let cand: Vec<u32> = d[seq.len()..].to_vec();
        proposed += cand.len();
        // verify [next, cand...] in one pass: positions seq.len()-1 .. seq.len()-1+k
        let start = seq.len() - 1;
        let mut block = vec![next];
        block.extend(&cand);
        let eb = s.embed(&block)?;
        let hs = fwd(&mut s, eb, start)?;
        let lgs = s.lm_head_many(&hs)?;
        passes += 1;
        // accept draft tokens while the target agrees
        let mut acc = 0;
        for i in 0..cand.len() {
            if full::argmax(&lgs[i]) == cand[i] && seq.len() - ids.len() < ntok {
                seq.push(cand[i]);
                acc += 1;
            } else {
                break;
            }
        }
        accepted_total += acc;
        last_logits = lgs[acc].clone();
        // roll back KV entries of rejected positions
        s.truncate_kv(start + 1 + acc);
    }
    let gen_s = t1.elapsed().as_secs_f64();
    let generated = seq.len() - ids.len();
    let rounds = s.stats.round_trips - rounds_prefill;
    s.finish()?;
    // reference: plain greedy decoding of the target model
    let mut refseq = ids.clone();
    for _ in 0..generated {
        let lg = public.baseline_logits(&refseq)?;
        let row = lg.get(refseq.len() - 1)?.to_vec1::<f32>()?;
        let r64: Vec<f64> = row.iter().map(|v| *v as f64).collect();
        refseq.push(full::argmax(&r64));
    }
    let _ = (passes, draft_s);
    Ok(SpecResult {
        model: crate::model_id(),
        draft: draft.map(|d| d.model_id.clone()),
        k,
        parties,
        threshold,
        freivalds,
        latency_ms_one_way: lat,
        prompt_tokens: ids.len(),
        generated,
        prefill_s: prefill,
        per_token_s: gen_s / generated as f64,
        tokens_per_s: generated as f64 / gen_s,
        rounds_per_token: rounds as f64 / generated as f64,
        acceptance: if proposed > 0 { accepted_total as f64 / proposed as f64 } else { 0.0 },
        identical_to_greedy: seq == refseq,
        text: public.decode(&seq[ids.len()..]),
    })
}

/// The recommended production configuration across models and latencies.
pub fn benchmark_final(out_dir: &Path, ntok: usize) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let mut rows: Vec<SpecResult> = Vec::new();
    let small = latent0::model::load_public_model("HuggingFaceTB/SmolLM2-135M-Instruct")?;
    for (model, draft) in [("HuggingFaceTB/SmolLM2-135M-Instruct", false), ("HuggingFaceTB/SmolLM2-360M-Instruct", false), ("HuggingFaceTB/SmolLM2-360M-Instruct", true)] {
        unsafe { std::env::set_var("LATENT0_MODEL", model) };
        let public = latent0::model::load_public_model(model)?;
        for lat in [0u64, 5, 25, 50] {
            let r = spec_run(&public, if draft { Some(&small) } else { None }, "The capital of Finland is", 4, ntok, 4, Some(2), false, true, lat)?;
            println!(
                "{:<38} spec={:<5} lat={:>2}ms  prefill {:>5.2}s  {:>6.3} s/token ({:>5.2} tok/s)  rounds/token {:>5.1}  accept {:>3.0}%  identical {}",
                model, draft, lat, r.prefill_s, r.per_token_s, r.tokens_per_s, r.rounds_per_token, r.acceptance * 100.0, r.identical_to_greedy
            );
            rows.push(r);
        }
    }
    unsafe { std::env::remove_var("LATENT0_MODEL") };
    std::fs::write(out_dir.join("final.json"), serde_json::to_string_pretty(&rows)?)?;
    let mut md = String::from("# Final system benchmark (generated by `latent0-ckks benchmark-final`)\n\nRecommended configuration: Shamir t=2 of n=4 parties (privacy against any 2 colluding workers, tolerates 1 dead/slow worker), Freivalds verification every round, fused 2-rounds-per-layer protocol, greedy decoding; optional speculative decoding with a LOCAL plaintext SmolLM2-135M draft (k=4). All 4 parties + client on ONE 2017 4-core laptop; one-way latency simulated per message.\n\n| model | speculative | one-way latency | prefill (5 tok) | s/token | tokens/s | rounds/token | draft acceptance | output identical to plaintext greedy |\n|---|---|---|---|---|---|---|---|---|\n");
    for r in &rows {
        md += &format!(
            "| {} | {} | {} ms | {:.2} s | {:.3} | {:.2} | {:.1} | {} | {} |\n",
            r.model.rsplit('/').next().unwrap(),
            if r.draft.is_some() { "k=4" } else { "no" },
            r.latency_ms_one_way,
            r.prefill_s,
            r.per_token_s,
            r.tokens_per_s,
            r.rounds_per_token,
            if r.draft.is_some() { format!("{:.0}%", r.acceptance * 100.0) } else { "-".into() },
            r.identical_to_greedy
        );
    }
    std::fs::write(out_dir.join("final.md"), md)?;
    println!("Written: {0}/final.json, {0}/final.md", out_dir.display());
    Ok(())
}
