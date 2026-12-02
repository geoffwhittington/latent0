//! `latent0 benchmark`: equivalence, performance and attack evaluation over
//! several prompts and several independent keys. Writes `results/benchmark.json`
//! and `results/benchmark.md`.
//!
//! This harness is a TRUSTED research driver: it holds keys and ground truth.
//! The processing step still runs in the real isolated child process, and the
//! attacks only receive an `AttackerView` (no key).

use crate::attacks::{self, AttackerView};
use crate::inference::{
    self, GeometryStats, KNOWN_MS, ScoredAttack, chosen_plaintext_ids, encrypt_with, geometry_stats, ground_truth_ids,
    human_bytes, peak_rss_bytes, prepare, run_worker_process,
};
use crate::key::{PrivateKey, ResidualKind, TransformSpec};
use crate::model::{self, PublicModel, top_k};
use crate::payload::Payload;
use crate::transform::Secrets;
use anyhow::Result;
use candle_core::Tensor;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

pub const PROMPTS: [(&str, &str); 4] = [
    ("short", "The capital of Finland is"),
    ("medium", "Explain why the sky appears blue."),
    ("numeric", "A customer has a balance of 85000 euros."),
    (
        "long",
        "Maria Virtanen, born 14 March 1987, lives at 22 Example Street in Tampere. Her synthetic account number is \
         FI00 1234 5600 0007 85 and her monthly salary is 4,350 euros. She asked the bank to explain why her \
         mortgage interest rose from 3.1 percent to 4.6 percent last year, and whether refinancing over twenty \
         years would lower her payments. The advisor should summarise the options and the main risks in plain \
         language, then recommend the next step.",
    ),
];

#[derive(Serialize, Clone)]
pub struct Equivalence {
    pub max_abs_logit_error: f64,
    pub mean_abs_logit_error: f64,
    pub max_abs_hidden_error: f64,
    pub top1_agreement: f64,
    pub top10_agreement: f64,
    pub next_token_match: bool,
    pub baseline_next_token: String,
    pub recovered_next_token: String,
}

#[derive(Serialize, Clone)]
pub struct CaseResult {
    pub key: String,
    pub transformation: String,
    pub prompt: String,
    pub tokens: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub encrypt_ms: f64,
    pub baseline_forward_ms: f64,
    pub transformed_forward_inprocess_ms: f64,
    pub processor_forward_ms: f64,
    pub processor_weight_transfer_ms: f64,
    pub processor_peak_rss: u64,
    pub processor_saw_key_env: bool,
    pub equivalence: Equivalence,
    pub geometry: GeometryStats,
    pub attacks: Vec<ScoredAttack>,
}

#[derive(Serialize)]
pub struct KeyResult {
    pub key: String,
    pub transformation: String,
    pub preparation_ms: f64,
}

#[derive(Serialize)]
pub struct CrossKey {
    pub prompt: String,
    pub key_a: String,
    pub key_b: String,
    pub relative_payload_difference: f64,
    pub same_next_token: bool,
}

#[derive(Serialize)]
pub struct Report {
    pub model_id: String,
    pub model_download_bytes: u64,
    pub model_load_ms: f64,
    pub weights_sha256_before: String,
    pub weights_sha256_after: String,
    pub weights_mtime_unchanged: bool,
    pub large_files_written: Vec<String>,
    pub keys: Vec<KeyResult>,
    pub cases: Vec<CaseResult>,
    pub cross_key: Vec<CrossKey>,
    pub harness_peak_rss: u64,
    pub total_seconds: f64,
}

pub fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(crate::key::hex(&h.finalize()))
}

pub fn compare(public: &PublicModel, base: &Tensor, rec: &Tensor, hb: &Tensor, hr: &Tensor) -> Result<Equivalence> {
    let b = model::to_vec2(base)?;
    let r = model::to_vec2(rec)?;
    let (mut maxe, mut sum, mut cnt) = (0f64, 0f64, 0usize);
    let (mut t1, mut t10) = (0f64, 0f64);
    for (rb, rr) in b.iter().zip(&r) {
        for (x, y) in rb.iter().zip(rr) {
            let e = (*x as f64 - *y as f64).abs();
            maxe = maxe.max(e);
            sum += e;
            cnt += 1;
        }
        let kb: Vec<u32> = top_k(rb, 10).into_iter().map(|x| x.0).collect();
        let kr: Vec<u32> = top_k(rr, 10).into_iter().map(|x| x.0).collect();
        t1 += (kb[0] == kr[0]) as u8 as f64;
        t10 += kb.iter().filter(|x| kr.contains(x)).count() as f64 / 10.0;
    }
    let hmax = (hb - hr)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()? as f64;
    let n = b.len() as f64;
    let lb = top_k(b.last().unwrap(), 1)[0].0;
    let lr = top_k(r.last().unwrap(), 1)[0].0;
    Ok(Equivalence {
        max_abs_logit_error: maxe,
        mean_abs_logit_error: sum / cnt as f64,
        max_abs_hidden_error: hmax,
        top1_agreement: t1 / n,
        top10_agreement: t10 / n,
        next_token_match: lb == lr,
        baseline_next_token: public.decode(&[lb]),
        recovered_next_token: public.decode(&[lr]),
    })
}

fn large_files(dir: &Path, since: std::time::SystemTime, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.file_name().map(|n| n == "target" || n == ".git").unwrap_or(false) {
                continue;
            }
            if p.is_dir() {
                large_files(&p, since, out);
            } else if let Ok(m) = e.metadata() {
                // the executable itself (~ a few MB) is fine; transformed weights would be > 100 MB
                if m.len() > 100_000_000 && m.modified().map(|t| t >= since).unwrap_or(true) {
                    out.push(p.display().to_string());
                }
            }
        }
    }
}

pub fn run(model_id: &str, out_dir: &Path) -> Result<()> {
    let t_all = Instant::now();
    let start_wall = std::time::SystemTime::now();
    println!("Latent0 Benchmark\n");
    std::fs::create_dir_all(out_dir)?;
    let tmp = out_dir.join("tmp");
    std::fs::create_dir_all(&tmp)?;

    let files = model::fetch_model_files(model_id)?;
    let wpath = std::fs::canonicalize(&files.weights)?;
    let mtime0 = std::fs::metadata(&wpath)?.modified()?;
    print!("Hashing original weights... ");
    let sha0 = sha256_file(&wpath)?;
    println!("{}", &sha0[..16]);

    let t0 = Instant::now();
    let public = model::load_public_model(model_id)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("Model loaded in {load_ms:.0} ms ({} decoder params)", public.transformer.param_count());

    // Independent keys (in memory only; the benchmark never writes them to disk).
    let specs = [
        ("K1", TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: true }),
        ("K2", TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: true }),
        ("K3", TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: true }),
        ("K4", TransformSpec { residual: ResidualKind::Orthogonal, inner_gauge: false }),
        ("K5", TransformSpec { residual: ResidualKind::SignedPermutation, inner_gauge: true }),
    ];
    let known = chosen_plaintext_ids(public.transformer.cfg.vocab_size, *KNOWN_MS.iter().max().unwrap());
    let known_x = public.embed_ids(&known)?;

    // Baselines once per prompt.
    let mut baselines = Vec::new();
    for (name, text) in PROMPTS {
        let ids = public.tokenize(text)?;
        let x = public.embed_ids(&ids)?;
        let t0 = Instant::now();
        let h = public.transformer.forward_hidden(&x)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let logits = public.logits_from_hidden(&h)?;
        baselines.push((name, text, ids, h, logits, ms));
    }

    let mut keys = Vec::new();
    let mut cases = Vec::new();
    let mut payloads: Vec<(String, String, Tensor, String)> = Vec::new();
    for (kname, spec) in specs {
        let key = PrivateKey::generate(spec);
        let secrets = Secrets::derive(&key, &public.transformer);
        let (t, prep) = prepare(&public, &key)?;
        println!("\n[{kname}] {} — prepared transformed model in {:.0} ms", spec.id(), prep * 1e3);
        keys.push(KeyResult { key: kname.into(), transformation: spec.id(), preparation_ms: prep * 1e3 });
        let known_xp = secrets.forward_rows(&known_x)?;
        for (pname, text, ids, hb, lb, base_ms) in &baselines {
            let inp = tmp.join(format!("{kname}-{pname}.in.latent0"));
            let outp = tmp.join(format!("{kname}-{pname}.out.latent0"));
            let t0 = Instant::now();
            let er = encrypt_with(&public, &key, text, &inp)?;
            let enc_ms = t0.elapsed().as_secs_f64() * 1e3;
            // real isolated processor child
            let st = run_worker_process(&t, &inp, &outp)?;
            // in-process transformed forward for a like-for-like latency comparison
            let pin = Payload::read(&inp)?;
            let xp = pin.tensor()?;
            let t0 = Instant::now();
            let _ = t.forward_hidden(&xp)?;
            let tf_ms = t0.elapsed().as_secs_f64() * 1e3;
            let pout = Payload::read(&outp)?;
            let rec_logits = inference::decrypt_logits(&public, &key, &pout)?;
            let hr = secrets.inverse_rows(&pout.tensor()?)?;
            let eq = compare(&public, lb, &rec_logits, hb, &hr)?;
            let geo = geometry_stats(&public.embed_ids(ids)?, &xp)?;
            // attacks (attacker view only)
            let view = AttackerView { payload: &xp, transformed: &t, public: &public, known_pairs: Some((&known, &known_xp)) };
            let outs = attacks::run_all(&view, &KNOWN_MS)?;
            let (truth, _) = ground_truth_ids(&public, &secrets, &xp)?;
            assert_eq!(&truth, ids, "ground truth mismatch");
            let scored = inference::score(&public, &secrets, &truth, &outs);
            println!(
                "  {pname:<8} tok={:<4} in={:<9} next: base={:?} rec={:?} maxerr={:.2e} top1={:.0}% top10={:.0}% | E-acc={:.0}% B1-acc={:.0}%",
                er.tokens,
                human_bytes(st.input_bytes),
                eq.baseline_next_token,
                eq.recovered_next_token,
                eq.max_abs_logit_error,
                eq.top1_agreement * 100.0,
                eq.top10_agreement * 100.0,
                scored.iter().find(|s| s.id == "E").and_then(|s| s.token_accuracy).unwrap_or(0.0) * 100.0,
                scored.iter().find(|s| s.id == "B1").and_then(|s| s.token_accuracy).unwrap_or(0.0) * 100.0,
            );
            payloads.push((kname.to_string(), pname.to_string(), xp.clone(), eq.recovered_next_token.clone()));
            cases.push(CaseResult {
                key: kname.into(),
                transformation: spec.id(),
                prompt: pname.to_string(),
                tokens: er.tokens,
                input_bytes: st.input_bytes,
                output_bytes: st.output_bytes,
                encrypt_ms: enc_ms,
                baseline_forward_ms: *base_ms,
                transformed_forward_inprocess_ms: tf_ms,
                processor_forward_ms: st.forward_secs * 1e3,
                processor_weight_transfer_ms: st.weight_receive_secs * 1e3,
                processor_peak_rss: st.peak_rss_bytes,
                processor_saw_key_env: st.key_env_present,
                equivalence: eq,
                geometry: geo,
                attacks: scored,
            });
            let _ = std::fs::remove_file(&inp);
            let _ = std::fs::remove_file(&outp);
        }
    }

    let mut cross_key = Vec::new();
    for i in 0..payloads.len() {
        for j in (i + 1)..payloads.len() {
            let (a, b) = (&payloads[i], &payloads[j]);
            if a.1 == b.1 && a.0 < b.0 {
                let diff = (&a.2 - &b.2)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                let n = a.2.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                cross_key.push(CrossKey {
                    prompt: a.1.clone(),
                    key_a: a.0.clone(),
                    key_b: b.0.clone(),
                    relative_payload_difference: (diff / n) as f64,
                    same_next_token: a.3 == b.3,
                });
            }
        }
    }

    let sha1 = sha256_file(&wpath)?;
    let mtime1 = std::fs::metadata(&wpath)?.modified()?;
    let mut large = Vec::new();
    large_files(Path::new("."), start_wall, &mut large);
    large_files(&std::env::temp_dir(), start_wall, &mut large);
    let _ = std::fs::remove_dir(&tmp);

    let report = Report {
        model_id: model_id.into(),
        model_download_bytes: files.total_size(),
        model_load_ms: load_ms,
        weights_sha256_before: sha0.clone(),
        weights_sha256_after: sha1.clone(),
        weights_mtime_unchanged: mtime0 == mtime1,
        large_files_written: large,
        keys,
        cases,
        cross_key,
        harness_peak_rss: peak_rss_bytes(false),
        total_seconds: t_all.elapsed().as_secs_f64(),
    };
    std::fs::write(out_dir.join("benchmark.json"), serde_json::to_string_pretty(&report)?)?;
    std::fs::write(out_dir.join("benchmark.md"), markdown(&report))?;
    println!("\nOriginal weights unchanged: {}", sha0 == sha1 && report.weights_mtime_unchanged);
    println!("Written: {}/benchmark.json, {}/benchmark.md", out_dir.display(), out_dir.display());
    Ok(())
}

fn pct(x: Option<f64>) -> String {
    x.map(|a| format!("{:.0}%", a * 100.0)).unwrap_or("-".into())
}

fn markdown(r: &Report) -> String {
    let mut s = String::new();
    s += "# Latent0 benchmark results (generated by `latent0 benchmark`)\n\n";
    s += &format!("- Model: `{}`\n- Model download size: {}\n- Model load time: {:.0} ms\n", r.model_id, human_bytes(r.model_download_bytes), r.model_load_ms);
    s += &format!(
        "- model.safetensors SHA-256 before: `{}`\n- model.safetensors SHA-256 after:  `{}`\n- mtime unchanged: {}\n- Files >100 MB written in project dir / temp dir: {:?}\n- Harness peak RSS: {}\n- Total benchmark time: {:.0} s\n\n",
        r.weights_sha256_before, r.weights_sha256_after, r.weights_mtime_unchanged, r.large_files_written, human_bytes(r.harness_peak_rss), r.total_seconds
    );
    s += "## Keys\n\n| key | transformation | preparation |\n|---|---|---|\n";
    for k in &r.keys {
        s += &format!("| {} | `{}` | {:.0} ms |\n", k.key, k.transformation, k.preparation_ms);
    }
    s += "\n## Equivalence and performance\n\n| key | prompt | tokens | in / out file | baseline next | recovered next | max abs logit err | mean abs logit err | max abs hidden err | top-1 | top-10 | baseline fwd | transformed fwd (in-proc) | processor fwd | weight transfer | processor peak RSS |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for c in &r.cases {
        let e = &c.equivalence;
        s += &format!(
            "| {} | {} | {} | {} / {} | {:?} | {:?} | {:.2e} | {:.2e} | {:.2e} | {:.0}% | {:.0}% | {:.0} ms | {:.0} ms | {:.0} ms | {:.0} ms | {} |\n",
            c.key, c.prompt, c.tokens, human_bytes(c.input_bytes), human_bytes(c.output_bytes), e.baseline_next_token, e.recovered_next_token,
            e.max_abs_logit_error, e.mean_abs_logit_error, e.max_abs_hidden_error, e.top1_agreement * 100.0, e.top10_agreement * 100.0,
            c.baseline_forward_ms, c.transformed_forward_inprocess_ms, c.processor_forward_ms, c.processor_weight_transfer_ms, human_bytes(c.processor_peak_rss)
        );
    }
    s += "\n## Attacks (token-recovery accuracy; key error = ‖Q̂−Q‖F/‖Q‖F)\n\n| key | prompt | A | B1 | B2 | C16 | C64 | C256 | C576 | C1024 | D1 | D2 | D2 key err | E | geometry: max rel norm change |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for c in &r.cases {
        let g = |id: &str| c.attacks.iter().find(|a| a.id == id);
        let acc = |id: &str| pct(g(id).and_then(|a| a.token_accuracy));
        s += &format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1e} |\n",
            c.key, c.prompt, acc("A"), acc("B1"), acc("B2"), acc("C16"), acc("C64"), acc("C256"), acc("C576"), acc("C1024"), acc("D1"), acc("D2"),
            g("D2").and_then(|a| a.key_rel_error).map(|e| format!("{e:.1e}")).unwrap_or("-".into()),
            acc("E"), c.geometry.max_rel_norm_change
        );
    }
    s += "\n## Attack E reconstructions (synthetic prompts only)\n\n";
    for c in r.cases.iter().filter(|c| c.key == "K1") {
        if let Some(e) = c.attacks.iter().find(|a| a.id == "E") {
            s += &format!("- **{}** ({}): `{:?}`\n", c.prompt, pct(e.token_accuracy), e.recovered_text.clone().unwrap_or_default());
        }
    }
    s += "\n## Different keys, same prompt\n\n| prompt | key A | key B | ‖X'_A − X'_B‖/‖X'_A‖ | same recovered next token |\n|---|---|---|---|---|\n";
    for x in &r.cross_key {
        s += &format!("| {} | {} | {} | {:.3} | {} |\n", x.prompt, x.key_a, x.key_b, x.relative_payload_difference, x.same_next_token);
    }
    s
}
