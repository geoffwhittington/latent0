//! The user-facing workflows: encrypt, process (trusted launcher + untrusted
//! worker child), decrypt, baseline, attack.
//!
//! Trust boundary:
//!
//! ```text
//!  trusted launcher (`latent0 process`)          untrusted worker (`latent0 worker`)
//!  ─ loads private key                           ─ env cleared, never opens the key
//!  ─ loads public HF model (read-only)           ─ receives ONLY transformed decoder
//!  ─ builds transformed decoder in memory  ──pipe──▶ weights over stdin (anonymous pipe)
//!  ─ never touches the payload contents          ─ reads input.latent0, runs forward pass
//!                                                ─ writes output.latent0
//! ```

use crate::attacks::{self, AttackOutcome, AttackerView};
use crate::key::{PrivateKey, TransformSpec, default_key_path};
use crate::model::{self, PublicModel, Transformer, top_k};
use crate::payload::{self, Header, Payload, PayloadKind};
use crate::transform::{Secrets, transform_transformer};
use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use zeroize::Zeroize;

#[cfg(unix)]
pub fn peak_rss_bytes(children: bool) -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        let who = if children { libc::RUSAGE_CHILDREN } else { libc::RUSAGE_SELF };
        libc::getrusage(who, &mut ru);
        let v = ru.ru_maxrss as u64;
        if cfg!(target_os = "macos") { v } else { v * 1024 }
    }
}

/// The Unix self/child peak-RSS accounting used by the research benchmark is unavailable.
#[cfg(not(unix))]
pub fn peak_rss_bytes(_children: bool) -> u64 {
    0
}

pub fn human_bytes(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.1} KB", b / 1e3)
    } else {
        format!("{b} B")
    }
}

fn short_name(model_id: &str) -> &str {
    model_id.rsplit('/').next().unwrap_or(model_id)
}

pub fn make_header(kind: PayloadKind, model_id: &str, key: &PrivateKey) -> Header {
    Header {
        kind,
        model_id: model_id.to_string(),
        transformation: key.spec.id(),
        key_id: key.key_id_hex(),
        shape: [0, 0],
        dtype: "f32".into(),
        position_offset: 0,
    }
}

// --------------------------------------------------------------------------- encrypt

pub struct EncryptReport {
    pub tokens: usize,
    pub bytes: usize,
}

/// Trusted requester: tokenize, embed, transform, serialize.
pub fn encrypt_with(public: &PublicModel, key: &PrivateKey, text: &str, out: &Path) -> Result<EncryptReport> {
    let mut ids = public.tokenize(text)?;
    let x = public.embed_ids(&ids)?;
    let secrets = Secrets::derive(key, &public.transformer);
    let xp = secrets.forward_rows(&x)?;
    let p = Payload::from_tensor(make_header(PayloadKind::TransformedInputEmbeddings, &public.model_id, key), &xp)?;
    let bytes = p.write(out)?;
    let n = ids.len();
    ids.zeroize();
    Ok(EncryptReport { tokens: n, bytes })
}

pub fn cmd_encrypt(text: Option<String>, output: PathBuf, key_path: Option<PathBuf>, model_id: &str) -> Result<()> {
    let mut text = match text {
        Some(t) => t,
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).context("reading stdin")?;
            if s.ends_with('\n') {
                s.pop();
                if s.ends_with('\r') {
                    s.pop();
                }
            }
            s
        }
    };
    ensure!(!text.is_empty(), "empty input");
    println!("Latent0 Encrypt\n");
    let public = model::load_public_model(model_id)?;
    let kp = key_path.unwrap_or_else(default_key_path);
    let (key, created) = PrivateKey::load_or_generate(&kp, TransformSpec::default())?;
    if created {
        println!("Generated new private key: {} (mode 0600)", kp.display());
    }
    let r = encrypt_with(&public, &key, &text, &output)?;
    text.zeroize();
    println!("Input tokens: {}", r.tokens);
    println!("Transformation: {}", key.spec.id());
    println!("Key id (non-secret): {}", key.key_id_hex());
    println!("Payload size: {}", human_bytes(r.bytes as u64));
    println!("\nWritten: {}", output.display());
    Ok(())
}

// --------------------------------------------------------------------------- process

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkerStats {
    pub weight_receive_secs: f64,
    pub forward_secs: f64,
    pub total_secs: f64,
    pub peak_rss_bytes: u64,
    pub seq_len: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub key_env_present: bool,
}

/// Spawn `latent0 <args>` as an isolated child, stream the transformed decoder
/// (and optional extra bytes) into its stdin, and return its stdout.
pub fn spawn_untrusted(args: &[&str], t: &Transformer, extra: &[u8], keep_hf_env: bool) -> Result<Vec<u8>> {
    let exe = std::env::current_exe()?;
    let mut cmd = Command::new(exe);
    cmd.args(args).env_clear().env("LATENT0_ROLE", "untrusted");
    if keep_hf_env {
        // the attacker is allowed to download the PUBLIC model
        for k in ["HOME", "HF_HOME", "HF_HUB_CACHE", "HF_ENDPOINT", "PATH"] {
            if let Some(v) = std::env::var_os(k) {
                cmd.env(k, v);
            }
        }
    }
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
    let mut stdin = std::io::BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap());
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        stdout.read_to_end(&mut v).map(|_| v)
    });
    let w = payload::write_transformer(&mut stdin, t).and_then(|_| {
        stdin.write_all(extra)?;
        stdin.flush()?;
        Ok(())
    });
    drop(stdin); // close the pipe
    let status = child.wait()?;
    let out = reader.join().map_err(|_| anyhow::anyhow!("reader thread panicked"))??;
    w?;
    if !status.success() {
        bail!("untrusted worker failed: {status}");
    }
    Ok(out)
}

pub fn prepare(public: &PublicModel, key: &PrivateKey) -> Result<(Transformer, f64)> {
    let t0 = Instant::now();
    let secrets = Secrets::derive(key, &public.transformer);
    let t = transform_transformer(&public.transformer, &secrets)?;
    Ok((t, t0.elapsed().as_secs_f64()))
}

pub fn run_worker_process(t: &Transformer, input: &Path, output: &Path) -> Result<WorkerStats> {
    let out = spawn_untrusted(
        &["worker-payload", &input.to_string_lossy(), &output.to_string_lossy()],
        t,
        &[],
        false,
    )?;
    Ok(serde_json::from_slice(&out).context("parsing worker stats")?)
}

/// `latent0 process`: the trusted preparation step + the untrusted processor child.
pub fn cmd_process(input: PathBuf, output: PathBuf, key_path: Option<PathBuf>, model_id: &str) -> Result<()> {
    let t_all = Instant::now();
    println!("Latent0 Processor\n");
    println!("Model: {}", short_name(model_id));
    println!("Device: CPU (FP32)\n");
    // Only the non-secret header is inspected here, to pick the right key/model.
    let p = Payload::read(&input)?;
    ensure!(p.header.kind == PayloadKind::TransformedInputEmbeddings, "input is not a transformed-input payload");
    ensure!(p.header.model_id == model_id, "payload is for model {}", p.header.model_id);
    drop(p);
    println!("[trusted preparer] Loading model...");
    let t0 = Instant::now();
    let public = model::load_public_model(model_id)?;
    let load_s = t0.elapsed().as_secs_f64();
    let key = PrivateKey::load(&key_path.unwrap_or_else(default_key_path))?;
    let hdr = Payload::read(&input)?.header;
    ensure!(hdr.key_id == key.key_id_hex(), "payload was produced with a different key");
    ensure!(hdr.transformation == key.spec.id(), "transformation mismatch");
    println!("[trusted preparer] Preparing transformed model in memory...");
    let (t, prep_s) = prepare(&public, &key)?;
    drop(key);
    drop(public);
    println!("[trusted preparer] Launching isolated processor (weights via anonymous pipe, no key)...\n");
    let st = run_worker_process(&t, &input, &output)?;
    drop(t);
    println!("\nInput: {} ({})", input.display(), human_bytes(st.input_bytes));
    println!("Output: {} ({})", output.display(), human_bytes(st.output_bytes));
    println!("\nModel loading time: {:.0} ms", load_s * 1e3);
    println!("Transformation preparation time: {:.0} ms", prep_s * 1e3);
    println!("Weight transfer to processor: {:.0} ms", st.weight_receive_secs * 1e3);
    println!("Processing time (transformed forward pass): {:.0} ms", st.forward_secs * 1e3);
    println!("Peak RAM processor: {}", human_bytes(st.peak_rss_bytes));
    println!("Processor saw private key: {}", if st.key_env_present { "YES (isolation broken)" } else { "no" });
    println!("Peak RAM preparer: {}", human_bytes(peak_rss_bytes(false)));
    println!("Total wall time: {:.0} ms", t_all.elapsed().as_secs_f64() * 1e3);
    println!("\nComplete.");
    Ok(())
}

/// The untrusted processor. It receives only transformed decoder weights (stdin)
/// and the transformed payload. It has no access to the key module's data.
pub fn cmd_worker(input: PathBuf, output: PathBuf) -> Result<()> {
    let t_all = Instant::now();
    let key_env_present = std::env::var_os("LATENT0_KEY").is_some();
    if std::env::var_os("LATENT0_ROLE").as_deref() != Some(std::ffi::OsStr::new("untrusted")) {
        bail!("`worker` is internal; use `latent0 process`");
    }
    let t0 = Instant::now();
    let mut stdin = std::io::BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let t = payload::read_transformer(&mut stdin)?;
    let recv = t0.elapsed().as_secs_f64();
    eprintln!("[untrusted processor] Received transformed model ({} params)", t.param_count());
    eprintln!("[untrusted processor] Loading transformed payload...");
    let p = Payload::read(&input)?;
    ensure!(p.header.kind == PayloadKind::TransformedInputEmbeddings, "wrong payload kind");
    ensure!(p.header.shape[1] == t.cfg.hidden_size, "payload hidden size mismatch");
    let x = p.tensor()?;
    eprintln!("[untrusted processor] Running transformed inference ({} positions)...", p.header.shape[0]);
    let t1 = Instant::now();
    let h = t.forward_hidden(&x)?;
    let fwd = t1.elapsed().as_secs_f64();
    let mut hdr = p.header.clone();
    hdr.kind = PayloadKind::TransformedFinalHidden;
    let out = Payload::from_tensor(hdr, &h)?;
    let ob = out.write(&output)?;
    let st = WorkerStats {
        weight_receive_secs: recv,
        forward_secs: fwd,
        total_secs: t_all.elapsed().as_secs_f64(),
        peak_rss_bytes: peak_rss_bytes(false),
        seq_len: p.header.shape[0],
        input_bytes: std::fs::metadata(&input)?.len(),
        output_bytes: ob as u64,
        key_env_present,
    };
    println!("{}", serde_json::to_string(&st)?);
    Ok(())
}

// --------------------------------------------------------------------------- decrypt

/// Trusted requester: undo `Q`, apply final norm + LM head. Returns logits `[seq, vocab]`.
pub fn decrypt_logits(public: &PublicModel, key: &PrivateKey, p: &Payload) -> Result<Tensor> {
    ensure!(p.header.kind == PayloadKind::TransformedFinalHidden, "not a processor output payload");
    ensure!(p.header.model_id == public.model_id, "model mismatch");
    ensure!(p.header.key_id == key.key_id_hex(), "payload was produced with a different key");
    ensure!(p.header.transformation == key.spec.id(), "transformation mismatch");
    let secrets = Secrets::derive(key, &public.transformer);
    let h = secrets.inverse_rows(&p.tensor()?)?;
    public.logits_from_hidden(&h)
}

fn print_prediction(public: &PublicModel, logits: &Tensor, k: usize) -> Result<String> {
    let seq = logits.dim(0)?;
    let last = logits.get(seq - 1)?.to_vec1::<f32>()?;
    let probs = model::softmax(&last);
    let top = top_k(&last, k);
    let best = public.decode(&[top[0].0]);
    println!("Recovered next-token prediction:\n{}\n", best.trim());
    println!("Top-{k} (token id, probability, text):");
    for (id, _) in &top {
        println!("  {:>6}  {:>6.2}%  {:?}", id, probs[*id as usize] * 100.0, public.decode(&[*id]));
    }
    println!("\n(single forward pass: this is the next-token prediction, not a full generated response)");
    Ok(best)
}

pub fn cmd_decrypt(input: PathBuf, output: Option<PathBuf>, key_path: Option<PathBuf>, model_id: &str, k: usize) -> Result<()> {
    println!("Latent0 Decrypt\n");
    let p = Payload::read(&input)?;
    let public = model::load_public_model(model_id)?;
    let key = PrivateKey::load(&key_path.unwrap_or_else(default_key_path))?;
    let logits = decrypt_logits(&public, &key, &p)?;
    let best = print_prediction(&public, &logits, k)?;
    if let Some(o) = output {
        std::fs::write(&o, best.as_bytes())?;
        println!("\nWritten: {}", o.display());
    }
    Ok(())
}

pub fn cmd_baseline(text: String, model_id: &str, k: usize) -> Result<()> {
    println!("Latent0 Baseline (ordinary, untransformed inference)\n");
    let public = model::load_public_model(model_id)?;
    let ids = public.tokenize(&text)?;
    println!("Input tokens: {}", ids.len());
    let t0 = Instant::now();
    let logits = public.baseline_logits(&ids)?;
    println!("Forward pass: {:.0} ms\n", t0.elapsed().as_secs_f64() * 1e3);
    print_prediction(&public, &logits, k)?;
    Ok(())
}

// --------------------------------------------------------------------------- attack

pub const KNOWN_MS: [usize; 5] = [16, 64, 256, 576, 1024];

/// Public, deterministic choice of "chosen plaintext" token ids.
pub fn chosen_plaintext_ids(vocab: usize, n: usize) -> Vec<u32> {
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let mut seen = std::collections::HashSet::new();
    let mut v = Vec::new();
    while v.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let t = 256 + (s % (vocab as u64 - 256)) as u32;
        if seen.insert(t) {
            v.push(t);
        }
    }
    v
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredAttack {
    pub id: String,
    pub name: String,
    pub token_accuracy: Option<f64>,
    pub key_rel_error: Option<f64>,
    pub key_recovered: Option<bool>,
    pub recovered_text: Option<String>,
    pub note: String,
    pub seconds: f64,
}

pub fn score(public: &PublicModel, secrets: &Secrets, truth: &[u32], outs: &[AttackOutcome]) -> Vec<ScoredAttack> {
    let qn: f64 = secrets.q.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    outs.iter()
        .map(|o| {
            let acc = o.recovered_tokens.as_ref().map(|r| {
                r.iter().zip(truth).filter(|(a, b)| a == b).count() as f64 / truth.len() as f64
            });
            let kerr = o.q_estimate.as_ref().map(|q| {
                q.iter().zip(&secrets.q).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt() / qn
            });
            ScoredAttack {
                id: o.id.clone(),
                name: o.name.clone(),
                token_accuracy: acc,
                key_rel_error: kerr,
                key_recovered: kerr.map(|e| e < 1e-2),
                recovered_text: o.recovered_tokens.as_ref().map(|r| public.decode(r)),
                note: o.note.clone(),
                seconds: o.seconds,
            }
        })
        .collect()
}

/// Ground truth token ids from a transformed input payload (trusted: uses the key).
pub fn ground_truth_ids(public: &PublicModel, secrets: &Secrets, xp: &Tensor) -> Result<(Vec<u32>, f64)> {
    let x = secrets.inverse_rows(xp)?;
    let nn = attacks::Table::new(public.embed.clone())?.nearest(&x)?;
    let worst = nn.iter().map(|x| x.1).fold(0.0, f64::max);
    Ok((nn.into_iter().map(|x| x.0).collect(), worst))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryStats {
    pub max_rel_norm_change: f64,
    pub max_abs_cosine_change: f64,
}

pub fn geometry_stats(plain: &Tensor, transformed: &Tensor) -> Result<GeometryStats> {
    let a = model::to_vec2(plain)?;
    let b = model::to_vec2(transformed)?;
    let dot = |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum() };
    let mut mn: f64 = 0.0;
    let mut mc: f64 = 0.0;
    for i in 0..a.len() {
        let (na, nb) = (dot(&a[i], &a[i]).sqrt(), dot(&b[i], &b[i]).sqrt());
        mn = mn.max((na - nb).abs() / na);
        for j in 0..i {
            let ca = dot(&a[i], &a[j]) / (na * dot(&a[j], &a[j]).sqrt());
            let cb = dot(&b[i], &b[j]) / (nb * dot(&b[j], &b[j]).sqrt());
            mc = mc.max((ca - cb).abs());
        }
    }
    Ok(GeometryStats { max_rel_norm_change: mn, max_abs_cosine_change: mc })
}

fn encode_known(ids: &[u32], xp: &Tensor) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for i in ids {
        b.extend_from_slice(&i.to_le_bytes());
    }
    for x in xp.flatten_all()?.to_vec1::<f32>()? {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}

pub fn print_scored(scored: &[ScoredAttack]) {
    println!("{:<5} {:<72} {:>9} {:>12} {:>7}", "id", "attack", "tok-acc", "key-err", "secs");
    for s in scored {
        println!(
            "{:<5} {:<72} {:>9} {:>12} {:>7.2}",
            s.id,
            s.name,
            s.token_accuracy.map(|a| format!("{:.1}%", a * 100.0)).unwrap_or("-".into()),
            s.key_rel_error.map(|e| format!("{e:.2e}")).unwrap_or("-".into()),
            s.seconds
        );
    }
}

/// `latent0 attack input.latent0`: the attacks run inside an untrusted child that
/// receives exactly what the processor receives (+ chosen-plaintext pairs);
/// the trusted parent only scores the results.
pub fn cmd_attack(input: PathBuf, key_path: Option<PathBuf>, model_id: &str) -> Result<()> {
    println!("Latent0 Attack (processor-side adversary)\n");
    let public = model::load_public_model(model_id)?;
    let key = PrivateKey::load(&key_path.unwrap_or_else(default_key_path))?;
    let p = Payload::read(&input)?;
    ensure!(p.header.kind == PayloadKind::TransformedInputEmbeddings, "attack expects an input payload");
    ensure!(p.header.key_id == key.key_id_hex(), "payload was produced with a different key");
    let secrets = Secrets::derive(&key, &public.transformer);
    let (t, _) = prepare(&public, &key)?;
    let xp = p.tensor()?;
    let (truth, worst) = ground_truth_ids(&public, &secrets, &xp)?;
    ensure!(worst < 1e-3, "could not establish ground truth (key mismatch?)");
    let known = chosen_plaintext_ids(public.transformer.cfg.vocab_size, *KNOWN_MS.iter().max().unwrap());
    let known_xp = secrets.forward_rows(&public.embed_ids(&known)?)?;
    let geo = geometry_stats(&secrets.inverse_rows(&xp)?, &xp)?;
    println!("Transformation: {}", key.spec.id());
    println!("Payload positions: {}", truth.len());
    println!("Launching untrusted attacker process (transformed weights + payload + public model + chosen-plaintext pairs; NO key)...\n");
    let out = spawn_untrusted(
        &["attack-worker", &input.to_string_lossy()],
        &t,
        &encode_known(&known, &known_xp)?,
        true,
    )?;
    let outs: Vec<AttackOutcome> = serde_json::from_slice(&out)?;
    let scored = score(&public, &secrets, &truth, &outs);
    println!("\nScoring against ground truth (trusted side):\n");
    print_scored(&scored);
    println!(
        "\nGeometry leakage: max relative norm change {:.2e}, max |cosine change| {:.2e} (0 = perfectly preserved)",
        geo.max_rel_norm_change, geo.max_abs_cosine_change
    );
    if let Some(e) = scored.iter().find(|s| s.id == "E") {
        println!("\nAttack E reconstructed prompt: {:?}", e.recovered_text.clone().unwrap_or_default());
        println!("Attack E token accuracy: {:.1}%", e.token_accuracy.unwrap_or(0.0) * 100.0);
    }
    let any = scored.iter().filter(|s| s.token_accuracy.unwrap_or(0.0) >= 0.99).map(|s| s.id.clone()).collect::<Vec<_>>();
    if any.is_empty() {
        println!("\nNo tested attack fully recovered the input. (This is NOT a proof of security.)");
    } else {
        println!("\nVERDICT: the processor-side attacker recovered the input completely via attack(s): {}", any.join(", "));
    }
    Ok(())
}

pub fn cmd_attack_worker(input: PathBuf, model_id: &str) -> Result<()> {
    let mut stdin = std::io::BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let t = payload::read_transformer(&mut stdin)?;
    let mut u4 = [0u8; 4];
    stdin.read_exact(&mut u4)?;
    let m = u32::from_le_bytes(u4) as usize;
    ensure!(m <= 100_000, "too many known pairs");
    let mut ib = vec![0u8; m * 4];
    stdin.read_exact(&mut ib)?;
    let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let d = t.cfg.hidden_size;
    let mut xb = vec![0u8; m * d * 4];
    stdin.read_exact(&mut xb)?;
    let xv: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let known_xp = Tensor::from_vec(xv, (m, d), &Device::Cpu)?;
    eprintln!("[attacker] downloading/loading PUBLIC model {model_id} ...");
    let public = model::load_public_model(model_id)?;
    let p = Payload::read(&input)?;
    let xp = p.tensor()?;
    let view = AttackerView { payload: &xp, transformed: &t, public: &public, known_pairs: Some((&ids, &known_xp)) };
    let outs = attacks::run_all(&view, &KNOWN_MS)?;
    for o in &outs {
        let text = o.recovered_tokens.as_ref().map(|r| public.decode(r)).unwrap_or_default();
        eprintln!("[attacker] {:<4} {:<60} -> {:?}", o.id, o.name, truncate(&text, 80));
        if !o.note.is_empty() {
            eprintln!("[attacker]      {}", o.note);
        }
    }
    println!("{}", serde_json::to_string(&outs)?);
    Ok(())
}

pub fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}
