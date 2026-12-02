//! CKKS model-loading adapter for the reusable manifest registry.

use anyhow::Result;
use ed25519_dalek::SigningKey;
use latent0_kernel::QMatrix;
pub use latent0_registry::manifest::*;
pub use latent0_registry::slices;
pub use latent0_registry::{PROTOCOL, canonical, digest_str, hex, parse_digest, round_digest_str, sha256, unhex};

/// Load and quantize the selected model, then register its signed kernel shards.
pub fn register(
    store: &Store,
    model_id: &str,
    fused: bool,
    i32w: bool,
    granularity: &str,
    sk: &SigningKey,
) -> Result<RegisterReport> {
    let files = latent0::model::fetch_model_files(model_id)?;
    let revision = files
        .weights
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| s.len() >= 7)
        .unwrap_or_else(|| "unknown".into());

    let hash_started = std::time::Instant::now();
    let mut source_files = Vec::new();
    let mut sources: Vec<(String, &std::path::Path)> = vec![("config.json".into(), files.config.as_path())];
    if files.weight_files.len() == 1 {
        sources.push(("model.safetensors".into(), files.weights.as_path()));
    } else {
        for w in &files.weight_files {
            let name = w.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            sources.push((name, w.as_path()));
        }
    }
    sources.push(("tokenizer.json".into(), files.tokenizer.as_path()));
    for (name, path) in sources {
        let (bytes, sha256) = file_sha256(path)?;
        source_files.push(SourceFile {
            name: name.into(),
            bytes,
            sha256,
        });
    }
    let source_hash_s = hash_started.elapsed().as_secs_f64();
    let cfg = latent0::model::load_config(&files)?;
    let architecture = Architecture {
        family: match cfg.model_type.as_str() {
            "qwen2" => "qwen2".into(),
            // option-B MoE: the signed kernel is the dense view (all experts); routing is client-side
            "granitemoe" => "granitemoe".into(),
            t @ ("qwen3" | "qwen3_moe" | "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "deepseek_v2" | "deepseek_v3") => t.into(),
            _ => "llama".into(),
        },
        hidden_size: cfg.hidden_size as u64,
        intermediate_size: cfg.intermediate_size as u64,
        num_layers: cfg.num_hidden_layers as u64,
        num_attention_heads: cfg.num_attention_heads as u64,
        num_key_value_heads: cfg.num_key_value_heads as u64,
        head_dim: cfg.head_dim() as u64,
        vocab_size: cfg.vocab_size as u64,
        rope_theta: format!("{}", cfg.rope_theta),
        rms_norm_eps: format!("{:e}", cfg.rms_norm_eps),
        mla_stage1: cfg.mla.map(|m| latent0_registry::manifest::MlaStage1 {
            q_rows: m.q_lora.unwrap_or(cfg.num_attention_heads * (m.nope + m.rope)) as u64,
            q_lora: m.q_lora.is_some(),
            kv_rows: (m.kv_lora + m.rope) as u64,
        }),
        moe: cfg.moe.map(|m| latent0_registry::manifest::MoeArch {
            experts: m.experts as u64,
            expert_inter: m.expert_inter as u64,
            shared: m.shared as u64,
            dense_layers: m.dense_layers as u64,
        }),
    };
    // matrices as soon as each is quantised (written and dropped one by one)
    let mut stream = |f: &mut dyn FnMut(usize, usize, Vec<QMatrix>) -> Result<()>| {
        crate::ss::stream_quantized_parts(model_id, fused, i32w, None, |layer, first, mats| f(layer, first, mats))
            .map(|_| ())
    };
    let report = latent0_registry::manifest::register_stream(
        store,
        model_id,
        revision,
        source_files,
        architecture,
        fused,
        i32w,
        granularity,
        sk,
        source_hash_s,
        &mut stream,
    )?;

    // Also emit a signed thin-client bundle (config, tokenizer, and ONLY client-side tensors:
    // embeddings, 1D norms, biases, routers, MLA client maps) so remote clients never need to
    // download 14-756 GB of full HF safetensors checkpoints.
    write_and_verify_client_bundle(store, model_id, &report.model_digest, &files, sk)?;

    // Emit a signed public verifier-metadata artifact (wfrac, row_fracs, wbs, deltas, norms).
    // Contains ZERO secret randomness; lets cold verifiers skip scanning 14-143 GB of shards to
    // recompute deterministic public metadata.
    write_and_verify_verifier_meta(store, &report.model_digest, sk)?;
    Ok(report)
}

fn write_and_verify_verifier_meta(
    store: &Store,
    model_digest: &str,
    sk: &SigningKey,
) -> Result<()> {
    let man = store.load_verified(model_digest)?;
    let key = format!("{}|{}", model_digest, man.m.body.execution_plan_digest);
    let nl = man.m.body.architecture.num_layers as usize;
    let is_moe = man.m.body.architecture.moe.is_some();
    let (mut wfrac, mut row_fracs, mut wbs, mut deltas, mut norms) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut weight_fingerprints = std::collections::BTreeMap::new();
    let mut layers = 0usize;
    stream_kernel(
        &man,
        None,
        |d| read_store_payload_unhashed(store, &man, d),
        |layer, m| {
            anyhow::ensure!(layer == layers, "verifier-meta layers out of order");
            layers += 1;
            let tnames: Vec<String> = if layer < nl {
                let mut idx: Vec<(usize, String)> = man
                    .m
                    .body
                    .tensors
                    .iter()
                    .filter(|t| t.layer as usize == layer)
                    .map(|t| (t.index as usize, t.name.clone()))
                    .collect();
                idx.sort();
                idx.into_iter().map(|(_, n)| n).collect()
            } else {
                vec!["lm_head".to_string()]
            };
            for (q, tname) in m.iter().zip(&tnames) {
                // On sparse MoE models, `layers.*.gu` and `layers.*.down` are lazily verified per
                // routed expert, whereas dense backbone ops (`qkv`, `o`, `shared_gu`, `shared_down`,
                // `lm_head`) are verified up front in PREPROCESS_FV. Fingerprint every dense op.
                let skip_routed = is_moe
                    && (tname.ends_with(".gu") || tname.ends_with(".down"));
                if !skip_routed {
                    let seed = crate::verify::weight_fingerprint_seed(model_digest, tname, q.rows);
                    let probe = latent0_field::expand_seed(seed, q.rows);
                    let u = q.rt_mul_batch(&[probe.as_slice()]).into_iter().next().unwrap_or_default();
                    weight_fingerprints.insert(tname.clone(), crate::verify::hash_field_vec_hex(&u));
                }
            }
            wfrac.push(m.iter().map(|q| q.frac).collect());
            row_fracs.push(m.iter().map(|q| q.row_frac.clone()).collect());
            wbs.push(m.iter().map(|q| q.wbits_of()).collect());
            deltas.push(m.iter().map(|q| q.align_delta).collect());
            norms.push(m.iter().map(|q| q.max_row_norm()).collect());
            Ok(())
        },
    )?;
    let meta = crate::fvpool::Meta {
        key,
        wfrac,
        row_fracs,
        wbs,
        deltas,
        norms,
        weight_fingerprints,
    };
    let blob = serde_json::to_vec(&meta)?;
    let sha = digest_str(&blob);
    let blob_hex = hex(&parse_digest(&sha)?);
    let bytes = blob.len() as u64;

    let meta_dir = store.dir.join("verifier-meta");
    let origin_dir = store.origin.join("verifier-meta");
    let cdn_dir = store.cdn.join("verifier-meta");
    std::fs::create_dir_all(&meta_dir)?;
    std::fs::create_dir_all(&origin_dir)?;
    std::fs::create_dir_all(&cdn_dir)?;

    let origin_blob = origin_dir.join(&blob_hex);
    write_atomic(&origin_blob, &blob)?;
    let cdn_blob = cdn_dir.join(&blob_hex);
    if cdn_blob != origin_blob {
        let _ = std::fs::remove_file(&cdn_blob);
        if std::fs::hard_link(&origin_blob, &cdn_blob).is_err() {
            std::fs::copy(&origin_blob, &cdn_blob)?;
        }
    }

    let body = VerifierMetaBody {
        schema: VERIFIER_META_SCHEMA.into(),
        model_digest: model_digest.to_string(),
        execution_plan_digest: man.m.body.execution_plan_digest.clone(),
        signing: SigningInfo {
            algorithm: "ed25519".into(),
            key_id: key_id(&sk.verifying_key()),
        },
        bytes,
        sha256: sha,
    };
    let signed = sign_verifier_meta(body, sk)?;
    verify_verifier_meta(&signed, model_digest, &man.m.body.execution_plan_digest, &sk.verifying_key())?;
    let out_json = store.verifier_meta_path(model_digest)?;
    write_atomic(&out_json, &serde_json::to_vec_pretty(&signed)?)?;
    eprintln!(
        "  verifier-meta: {} layers ({:.2} MB, public model-only) -> {}",
        layers,
        bytes as f64 / 1e6,
        out_json.display()
    );
    Ok(())
}

/// Fetch and cryptographically verify registration-time public verifier metadata (`Meta`), if
/// published. Contains zero secret randomness; bound by Ed25519 signature to `(model_digest,
/// execution_plan_digest)`.
pub fn fetch_signed_verifier_meta(
    store: &Store,
    man: &Verified,
    model_digest: &str,
) -> Result<Option<crate::fvpool::Meta>> {
    let meta_path = store.verifier_meta_path(model_digest)?;
    let digest_hex = hex(&parse_digest(model_digest)?);
    let cdn_base = http_cdn_base(store);
    let agent = http_agent();

    let env_bytes = if meta_path.is_file() {
        Some(std::fs::read(&meta_path)?)
    } else if let Some(ref base) = cdn_base {
        match http_get_bytes_opt(&agent, &format!("{base}/verifier-meta/{digest_hex}.json"))? {
            Some(bytes) => {
                write_atomic(&meta_path, &bytes)?;
                Some(bytes)
            }
            None => None,
        }
    } else {
        None
    };

    let Some(env_bytes) = env_bytes else {
        return Ok(None);
    };
    let signed: SignedVerifierMeta = serde_json::from_slice(&env_bytes)?;
    let pk = store.public_key()?;
    verify_verifier_meta(&signed, model_digest, &man.m.body.execution_plan_digest, &pk)?;

    let blob_hex = hex(&parse_digest(&signed.body.sha256)?);
    let local_origin = store.origin.join("verifier-meta").join(&blob_hex);
    let local_cdn = store.cdn.join("verifier-meta").join(&blob_hex);
    let blob = if local_origin.is_file() {
        std::fs::read(&local_origin)?
    } else if local_cdn.is_file() {
        std::fs::read(&local_cdn)?
    } else if let Some(ref base) = cdn_base {
        http_get_bytes(&agent, &format!("{base}/verifier-meta/{blob_hex}"))?
    } else {
        return Ok(None);
    };

    anyhow::ensure!(
        blob.len() as u64 == signed.body.bytes && digest_str(&blob) == signed.body.sha256,
        "signed verifier-meta blob failed SHA-256 verification"
    );
    let meta: crate::fvpool::Meta = serde_json::from_slice(&blob)?;
    let expected_key = format!("{}|{}", model_digest, man.m.body.execution_plan_digest);
    anyhow::ensure!(meta.key == expected_key, "verifier-meta key mismatch");
    Ok(Some(meta))
}

fn write_and_verify_client_bundle(
    store: &Store,
    model_id: &str,
    model_digest: &str,
    files: &latent0::model::ModelFiles,
    sk: &SigningKey,
) -> Result<()> {
    let clients_meta_dir = store.dir.join("clients");
    let clients_origin_dir = store.origin.join("clients");
    let clients_cdn_dir = store.cdn.join("clients");
    std::fs::create_dir_all(&clients_meta_dir)?;
    std::fs::create_dir_all(&clients_origin_dir)?;
    std::fs::create_dir_all(&clients_cdn_dir)?;

    let digest_hex = hex(&parse_digest(model_digest)?);
    let tmp_weights = clients_meta_dir.join(format!("{digest_hex}.model.safetensors.tmp"));
    let (n_tensors, w_bytes) = latent0::model::export_client_safetensors(files, &tmp_weights)?;

    let mut bundle_files = Vec::new();
    let entries: Vec<(&str, &std::path::Path)> = vec![
        ("config.json", files.config.as_path()),
        ("tokenizer.json", files.tokenizer.as_path()),
        ("model.safetensors", tmp_weights.as_path()),
    ];
    let mut staged_paths = std::collections::BTreeMap::new();
    for (name, src) in entries {
        let (bytes, sha) = file_sha256(src)?;
        let blob_hex = hex(&parse_digest(&sha)?);
        let origin_blob = clients_origin_dir.join(&blob_hex);
        if !origin_blob.is_file() {
            if name == "model.safetensors" {
                std::fs::rename(src, &origin_blob)?;
            } else {
                std::fs::copy(src, &origin_blob)?;
            }
        } else if name == "model.safetensors" {
            let _ = std::fs::remove_file(src);
        }
        let cdn_blob = clients_cdn_dir.join(&blob_hex);
        if cdn_blob != origin_blob && !cdn_blob.is_file() {
            let _ = std::fs::hard_link(&origin_blob, &cdn_blob)
                .or_else(|_| std::fs::copy(&origin_blob, &cdn_blob).map(|_| ()));
        }
        staged_paths.insert(name.to_string(), origin_blob);
        bundle_files.push(ClientBundleFile {
            name: name.to_string(),
            bytes,
            sha256: sha,
        });
    }

    // Self-verify that the compact client bundle loads cleanly before signing & publishing.
    let verify_files = latent0::model::ModelFiles {
        config: staged_paths["config.json"].clone(),
        weights: staged_paths["model.safetensors"].clone(),
        weight_files: vec![staged_paths["model.safetensors"].clone()],
        tokenizer: staged_paths["tokenizer.json"].clone(),
    };
    let _ = latent0::model::load_client_model_from_files(model_id, verify_files)?;

    let body = ClientBundleBody {
        schema: CLIENT_BUNDLE_SCHEMA.into(),
        model_digest: model_digest.to_string(),
        model_id: model_id.to_string(),
        signing: SigningInfo {
            algorithm: "ed25519".into(),
            key_id: key_id(&sk.verifying_key()),
        },
        files: bundle_files,
        embed_table: None,
    };
    let signed = sign_client_bundle(body, sk)?;
    verify_client_bundle(&signed, model_digest, &sk.verifying_key())?;
    let out_json = store.client_bundle_path(model_digest)?;
    std::fs::write(&out_json, serde_json::to_vec_pretty(&signed)?)?;
    eprintln!(
        "  client bundle: {} tensors ({:.1} MB) -> {}",
        n_tensors,
        w_bytes as f64 / 1e6,
        out_json.display()
    );
    // Also emit the ultra-lightweight DPF-PIR client bundle (norms/biases/routers only, NO embed_tokens)
    // plus the content-addressed raw BF16 embed_tokens blob for workers.
    write_client_lite_bundle(store, model_id, model_digest, files, sk)?;
    Ok(())
}

/// Emit and sign the lightweight DPF-PIR client bundle (`clients/{digest}.lite.json`) containing
/// ONLY `config.json`, `tokenizer.json`, and 1D norms/biases/routers (zero `embed_tokens` bytes on
/// the client), plus the raw row-major BF16 `embed_tokens` blob for piece-0 workers.
pub fn write_client_lite_bundle(
    store: &Store,
    model_id: &str,
    model_digest: &str,
    files: &latent0::model::ModelFiles,
    sk: &SigningKey,
) -> Result<SignedClientBundle> {
    let clients_meta_dir = store.dir.join("clients");
    let clients_origin_dir = store.origin.join("clients");
    let clients_cdn_dir = store.cdn.join("clients");
    std::fs::create_dir_all(&clients_meta_dir)?;
    std::fs::create_dir_all(&clients_origin_dir)?;
    std::fs::create_dir_all(&clients_cdn_dir)?;

    let digest_hex = hex(&parse_digest(model_digest)?);
    let tmp_lite = clients_meta_dir.join(format!("{digest_hex}.lite.safetensors.tmp"));
    let (n_tensors, lite_bytes) = latent0::model::export_lite_client_safetensors(files, &tmp_lite)?;

    let tmp_embed = clients_meta_dir.join(format!("{digest_hex}.embed.bf16.tmp"));
    let (vocab, hidden, embed_bytes_raw) = latent0::model::export_embed_bf16_raw(files, &tmp_embed)?;
    let (embed_bytes, embed_sha) = file_sha256(&tmp_embed)?;
    anyhow::ensure!(embed_bytes == embed_bytes_raw, "embed blob size mismatch");
    let embed_hex = hex(&parse_digest(&embed_sha)?);
    let origin_embed = clients_origin_dir.join(&embed_hex);
    if !origin_embed.is_file() {
        std::fs::rename(&tmp_embed, &origin_embed)?;
    } else {
        let _ = std::fs::remove_file(&tmp_embed);
    }
    let cdn_embed = clients_cdn_dir.join(&embed_hex);
    if cdn_embed != origin_embed && !cdn_embed.is_file() {
        let _ = std::fs::hard_link(&origin_embed, &cdn_embed)
            .or_else(|_| std::fs::copy(&origin_embed, &cdn_embed).map(|_| ()));
    }

    let mut bundle_files = Vec::new();
    let entries: Vec<(&str, &std::path::Path)> = vec![
        ("config.json", files.config.as_path()),
        ("tokenizer.json", files.tokenizer.as_path()),
        ("model.safetensors", tmp_lite.as_path()),
    ];
    let mut staged_paths = std::collections::BTreeMap::new();
    for (name, src) in entries {
        let (bytes, sha) = file_sha256(src)?;
        let blob_hex = hex(&parse_digest(&sha)?);
        let origin_blob = clients_origin_dir.join(&blob_hex);
        if !origin_blob.is_file() {
            if name == "model.safetensors" {
                std::fs::rename(src, &origin_blob)?;
            } else {
                std::fs::copy(src, &origin_blob)?;
            }
        } else if name == "model.safetensors" {
            let _ = std::fs::remove_file(src);
        }
        let cdn_blob = clients_cdn_dir.join(&blob_hex);
        if cdn_blob != origin_blob && !cdn_blob.is_file() {
            let _ = std::fs::hard_link(&origin_blob, &cdn_blob)
                .or_else(|_| std::fs::copy(&origin_blob, &cdn_blob).map(|_| ()));
        }
        staged_paths.insert(name.to_string(), origin_blob);
        bundle_files.push(ClientBundleFile {
            name: name.to_string(),
            bytes,
            sha256: sha,
        });
    }

    // Self-verify the lite bundle loads cleanly with zero local embeddings
    let verify_files = latent0::model::ModelFiles {
        config: staged_paths["config.json"].clone(),
        weights: staged_paths["model.safetensors"].clone(),
        weight_files: vec![staged_paths["model.safetensors"].clone()],
        tokenizer: staged_paths["tokenizer.json"].clone(),
    };
    let pub_m = latent0::model::load_client_model_from_files(model_id, verify_files)?;
    anyhow::ensure!(!pub_m.has_local_embeddings(), "lite client bundle must not contain embed_tokens");

    let body = ClientBundleBody {
        schema: CLIENT_LITE_BUNDLE_SCHEMA.into(),
        model_digest: model_digest.to_string(),
        model_id: model_id.to_string(),
        signing: SigningInfo {
            algorithm: "ed25519".into(),
            key_id: key_id(&sk.verifying_key()),
        },
        files: bundle_files,
        embed_table: Some(EmbedTableMeta {
            vocab_size: vocab as u32,
            hidden_size: hidden as u32,
            dtype: "bf16".into(),
            bytes: embed_bytes,
            sha256: embed_sha,
        }),
    };
    let signed = sign_client_bundle(body, sk)?;
    verify_client_bundle(&signed, model_digest, &sk.verifying_key())?;
    let out_json = store.client_lite_bundle_path(model_digest)?;
    std::fs::write(&out_json, serde_json::to_vec_pretty(&signed)?)?;
    let total_static: u64 = signed.body.files.iter().map(|f| f.bytes).sum();
    eprintln!(
        "  client-lite bundle: {} tensors ({:.2} MB weights, {:.2} MB total static; remote embed {}x{} = {:.1} MB) -> {}",
        n_tensors,
        lite_bytes as f64 / 1e6,
        total_static as f64 / 1e6,
        vocab,
        hidden,
        embed_bytes as f64 / 1e6,
        out_json.display()
    );
    Ok(signed)
}

/// Public wrapper to backfill a signed `verifier-meta` artifact for an already-registered model.
pub fn write_verifier_meta_for_existing(store: &Store, model_digest: &str, sk: &SigningKey) -> Result<()> {
    write_and_verify_verifier_meta(store, model_digest, sk)
}

/// Process-local registry of coordinator-signed remote `EmbedTableMeta` keyed by `model_digest`
/// (and `model_id`), populated when a lightweight client loads a `client-lite` bundle.
static EMBED_TABLE_REG: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, EmbedTableMeta>>> =
    std::sync::OnceLock::new();

pub fn register_embed_table_meta(model_digest: &str, model_id: &str, meta: EmbedTableMeta) {
    let m = EMBED_TABLE_REG.get_or_init(Default::default);
    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
    g.insert(model_digest.to_string(), meta.clone());
    g.insert(model_id.to_string(), meta);
}

pub fn get_embed_table_meta(model_digest: &str, model_id: &str) -> Option<EmbedTableMeta> {
    let m = EMBED_TABLE_REG.get_or_init(Default::default);
    let g = m.lock().unwrap_or_else(|e| e.into_inner());
    g.get(model_digest).or_else(|| g.get(model_id)).cloned()
}

static LAST_CLIENT_STATIC_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_CLIENT_DOWNLOADED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn last_client_bundle_bytes() -> (u64, u64) {
    (
        LAST_CLIENT_STATIC_BYTES.load(std::sync::atomic::Ordering::Relaxed),
        LAST_CLIENT_DOWNLOADED_BYTES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

// ------------------------------------------------------------------ thin client HTTP sync & streaming

fn http_agent() -> ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT
        .get_or_init(|| {
            ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(15))
                .timeout_read(std::time::Duration::from_secs(30))
                .timeout_write(std::time::Duration::from_secs(15))
                .max_idle_connections_per_host(32)
                .build()
        })
        .clone()
}

fn http_cdn_base(store: &Store) -> Option<String> {
    let url = store.cdn_url();
    if url.starts_with("http://") || url.starts_with("https://") {
        Some(url.trim_end_matches('/').to_string())
    } else {
        None
    }
}

fn env_http_cdn_base() -> Option<String> {
    let url = std::env::var("LATENT0_CDN_URL").ok()?;
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Some(trimmed.to_string())
    } else {
        None
    }
}

fn http_get_bytes(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut last_err = None;
    for attempt in 0..3u32 {
        match agent.get(url).set("User-Agent", "latent0-client/1.0").call() {
            Ok(resp) => {
                let mut buf = Vec::new();
                if let Err(e) = resp.into_reader().read_to_end(&mut buf) {
                    last_err = Some(anyhow::anyhow!("read {url}: {e}"));
                } else {
                    return Ok(buf);
                }
            }
            Err(ureq::Error::Status(404, _)) => {
                anyhow::bail!("HTTP 404 Not Found: {url}");
            }
            Err(e) => {
                last_err = Some(anyhow::anyhow!("GET {url}: {e}"));
            }
        }
        if attempt < 2 {
            std::thread::sleep(std::time::Duration::from_millis(500 * u64::from(attempt + 1)));
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("GET {url} failed")))
}

fn http_get_bytes_opt(agent: &ureq::Agent, url: &str) -> Result<Option<Vec<u8>>> {
    use std::io::Read;
    let mut last_err = None;
    for attempt in 0..3u32 {
        match agent.get(url).set("User-Agent", "latent0-client/1.0").call() {
            Ok(resp) => {
                let mut buf = Vec::new();
                if let Err(e) = resp.into_reader().read_to_end(&mut buf) {
                    last_err = Some(anyhow::anyhow!("read {url}: {e}"));
                } else {
                    return Ok(Some(buf));
                }
            }
            Err(ureq::Error::Status(404, _)) => return Ok(None),
            Err(e) => {
                last_err = Some(anyhow::anyhow!("GET {url}: {e}"));
            }
        }
        if attempt < 2 {
            std::thread::sleep(std::time::Duration::from_millis(500 * u64::from(attempt + 1)));
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("GET {url} failed")))
}

fn http_download_file(agent: &ureq::Agent, url: &str, dest: &std::path::Path, expected_bytes: u64, expected_sha256: &str) -> Result<()> {
    let parent = dest.parent().ok_or_else(|| anyhow::anyhow!("bad dest path"))?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".{}.part.{}",
        dest.file_name().and_then(|n| n.to_str()).unwrap_or("blob"),
        std::process::id()
    ));
    let mut last_err = None;
    for attempt in 0..3u32 {
        let res = (|| -> Result<()> {
            let resp = agent
                .get(url)
                .set("User-Agent", "latent0-client/1.0")
                .call()
                .map_err(|e| anyhow::anyhow!("GET {url}: {e}"))?;
            let mut reader = resp.into_reader();
            let file = std::fs::File::create(&tmp)?;
            let mut writer = std::io::BufWriter::with_capacity(256 << 10, file);
            let copied = std::io::copy(&mut reader, &mut writer)?;
            std::io::Write::flush(&mut writer)?;
            drop(writer);
            anyhow::ensure!(
                copied == expected_bytes,
                "downloaded {} has {} bytes, expected {}",
                url,
                copied,
                expected_bytes
            );
            let (actual_bytes, actual_sha) = file_sha256(&tmp)?;
            anyhow::ensure!(
                actual_bytes == expected_bytes && actual_sha == expected_sha256,
                "downloaded {} failed SHA-256 verification (got {}, expected {})",
                url,
                actual_sha,
                expected_sha256
            );
            std::fs::rename(&tmp, dest)?;
            Ok(())
        })();
        match res {
            Ok(()) => return Ok(()),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                last_err = Some(e);
                if attempt < 2 {
                    std::thread::sleep(std::time::Duration::from_millis(500 * u64::from(attempt + 1)));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("download {url} failed")))
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Sync small registry metadata (`coordinator.pub` and `aliases.json`) from `LATENT0_CDN_URL`
/// when running as a remote thin client with an empty or stale local registry directory.
pub fn sync_registry_index(registry_dir: &std::path::Path, model_id: &str) -> Result<()> {
    let Some(base) = env_http_cdn_base() else {
        return Ok(());
    };
    std::fs::create_dir_all(registry_dir.join("manifests"))?;
    std::fs::create_dir_all(registry_dir.join("clients"))?;
    let agent = http_agent();

    let pub_path = registry_dir.join("coordinator.pub");
    let pinned_pub = std::env::var("LATENT0_COORDINATOR_PUBKEY")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    if !pub_path.is_file() {
        if let Some(ref hex_pk) = pinned_pub {
            anyhow::ensure!(
                unhex(hex_pk)?.len() == 32,
                "LATENT0_COORDINATOR_PUBKEY must be 64 hex chars"
            );
            write_atomic(&pub_path, format!("{hex_pk}\n").as_bytes())?;
        } else {
            let bytes = http_get_bytes(&agent, &format!("{base}/coordinator.pub"))?;
            let hex_pk = std::str::from_utf8(&bytes)?.trim().to_ascii_lowercase();
            anyhow::ensure!(unhex(&hex_pk)?.len() == 32, "remote coordinator.pub is invalid");
            write_atomic(&pub_path, format!("{hex_pk}\n").as_bytes())?;
        }
    } else if let Some(ref hex_pk) = pinned_pub {
        let local_hex = std::fs::read_to_string(&pub_path)?.trim().to_ascii_lowercase();
        anyhow::ensure!(
            local_hex == *hex_pk,
            "local coordinator.pub does not match LATENT0_COORDINATOR_PUBKEY"
        );
    }

    let aliases_path = registry_dir.join("aliases.json");
    let want_q4 = q4_enabled();
    let has_model = aliases_path
        .is_file()
        .then(|| std::fs::read(&aliases_path).ok())
        .flatten()
        .and_then(|b| serde_json::from_slice::<std::collections::BTreeMap<String, String>>(&b).ok())
        .is_some_and(|map| {
            map.keys().any(|k| {
                if want_q4 {
                    k == &format!("{model_id}#unfused-q4") || k == &format!("{model_id}#fused-q4")
                } else {
                    k == model_id || k.starts_with(&format!("{model_id}#"))
                }
            })
        });
    // Always try to refresh the tiny (~1 KB) `aliases.json` from the CDN so re-registered
    // models never stick on a stale local digest (404 on old manifest); fall back to the
    // cached copy only if the network fetch fails and the model is already listed locally.
    match http_get_bytes(&agent, &format!("{base}/aliases.json")) {
        Ok(bytes) => {
            let _: std::collections::BTreeMap<String, String> = serde_json::from_slice(&bytes)?;
            write_atomic(&aliases_path, &bytes)?;
        }
        Err(e) if !has_model => return Err(e),
        Err(_) => {}
    }
    Ok(())
}

/// Ensure the signed manifest JSON for `model_digest` is cached locally in `store.dir/manifests/`.
/// The caller still verifies its Ed25519 signature and SHA-256 digest via `store.load_verified`.
pub fn ensure_manifest_cached(store: &Store, model_digest: &str) -> Result<()> {
    let path = store.manifest_path(model_digest)?;
    if path.is_file() {
        return Ok(());
    }
    let Some(base) = http_cdn_base(store) else {
        return Ok(());
    };
    let digest_hex = hex(&parse_digest(model_digest)?);
    let url = format!("{base}/manifests/{digest_hex}.json");
    let agent = http_agent();
    let bytes = http_get_bytes(&agent, &url)?;
    write_atomic(&path, &bytes)?;
    Ok(())
}

/// Load client-side tensors (embeddings, 1D norms, biases, routers, tokenizer, config) from a
/// coordinator-signed thin client bundle when available, avoiding 14–756 GB HF checkpoint
/// downloads on thin clients. Falls back cleanly to Hugging Face if the model has no client bundle.
pub fn load_or_fetch_client_model(
    model_id: &str,
    store: &Store,
    model_digest: &str,
) -> Result<latent0::model::PublicModel> {
    let embed_mode = std::env::var("LATENT0_EMBED_MODE")
        .unwrap_or_else(|_| "auto".into())
        .trim()
        .to_ascii_lowercase();
    let prefer_lite = embed_mode != "local";
    let require_lite = matches!(embed_mode.as_str(), "remote" | "remote-pir" | "pir" | "dpf-pir");

    let digest_hex = hex(&parse_digest(model_digest)?);
    let cdn_base = http_cdn_base(store);
    let agent = http_agent();

    let mut is_lite = false;
    let lite_path = store.client_lite_bundle_path(model_digest)?;
    let full_path = store.client_bundle_path(model_digest)?;

    let mut bundle_bytes = None;
    if prefer_lite {
        if lite_path.is_file() {
            bundle_bytes = Some(std::fs::read(&lite_path)?);
            is_lite = true;
        } else if let Some(ref base) = cdn_base {
            let url = format!("{base}/clients/{digest_hex}.lite.json");
            if let Some(bytes) = http_get_bytes_opt(&agent, &url)? {
                write_atomic(&lite_path, &bytes)?;
                bundle_bytes = Some(bytes);
                is_lite = true;
            }
        }
        if require_lite && !is_lite {
            anyhow::bail!(
                "LATENT0_EMBED_MODE={embed_mode} requested remote DPF-PIR embeddings, but no signed client-lite bundle exists for {model_id} ({digest_hex})"
            );
        }
    }
    if bundle_bytes.is_none() {
        bundle_bytes = if full_path.is_file() {
            Some(std::fs::read(&full_path)?)
        } else if let Some(ref base) = cdn_base {
            let url = format!("{base}/clients/{digest_hex}.json");
            match http_get_bytes_opt(&agent, &url)? {
                Some(bytes) => {
                    write_atomic(&full_path, &bytes)?;
                    Some(bytes)
                }
                None => None,
            }
        } else {
            None
        };
    }

    let Some(bundle_bytes) = bundle_bytes else {
        eprintln!(
            "thin client bundle: none published for {} ({}), falling back to Hugging Face cache",
            model_id,
            &digest_hex[..12.min(digest_hex.len())]
        );
        return latent0::model::load_client_model(model_id);
    };

    let bundle: SignedClientBundle = serde_json::from_slice(&bundle_bytes)?;
    let pk = store.public_key()?;
    verify_client_bundle(&bundle, model_digest, &pk)?;
    if let Some(ref et) = bundle.body.embed_table {
        register_embed_table_meta(model_digest, model_id, et.clone());
    }

    let cache_dir = store.dir.join("client-cache").join(if is_lite {
        format!("{digest_hex}-lite")
    } else {
        digest_hex.clone()
    });
    std::fs::create_dir_all(&cache_dir)?;

    let mut local_files = std::collections::BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut downloaded_bytes = 0u64;
    let t0 = std::time::Instant::now();

    for f in &bundle.body.files {
        anyhow::ensure!(
            !f.name.contains('/') && !f.name.contains('\\') && !f.name.contains(".."),
            "invalid filename in client bundle: {}",
            f.name
        );
        let dest = cache_dir.join(&f.name);
        let already_ok = dest.is_file()
            && std::fs::metadata(&dest).is_ok_and(|m| m.len() == f.bytes)
            && file_sha256(&dest).is_ok_and(|(b, sha)| b == f.bytes && sha == f.sha256);

        if !already_ok {
            let blob_hex = hex(&parse_digest(&f.sha256)?);
            let local_origin = store.origin.join("clients").join(&blob_hex);
            let local_cdn = store.cdn.join("clients").join(&blob_hex);
            let local_src = if local_origin.is_file() {
                Some(local_origin)
            } else if local_cdn.is_file() {
                Some(local_cdn)
            } else {
                None
            };
            if let Some(src) = local_src {
                let (b, sha) = file_sha256(&src)?;
                anyhow::ensure!(
                    b == f.bytes && sha == f.sha256,
                    "local client blob {} failed SHA-256 check",
                    f.name
                );
                let _ = std::fs::remove_file(&dest);
                if std::fs::hard_link(&src, &dest).is_err() {
                    std::fs::copy(&src, &dest)?;
                }
            } else {
                let base = cdn_base.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "client bundle blob {} missing locally and LATENT0_CDN_URL is not http(s)",
                        f.name
                    )
                })?;
                let url = format!("{base}/clients/{blob_hex}");
                http_download_file(&agent, &url, &dest, f.bytes, &f.sha256)?;
                downloaded_bytes += f.bytes;
            }
        }
        total_bytes += f.bytes;
        local_files.insert(f.name.clone(), dest);
    }

    let config = local_files
        .remove("config.json")
        .ok_or_else(|| anyhow::anyhow!("client bundle missing config.json"))?;
    let tokenizer = local_files
        .remove("tokenizer.json")
        .ok_or_else(|| anyhow::anyhow!("client bundle missing tokenizer.json"))?;
    let weights = local_files
        .remove("model.safetensors")
        .ok_or_else(|| anyhow::anyhow!("client bundle missing model.safetensors"))?;

    LAST_CLIENT_STATIC_BYTES.store(total_bytes, std::sync::atomic::Ordering::Relaxed);
    LAST_CLIENT_DOWNLOADED_BYTES.store(downloaded_bytes, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "{} client bundle: verified {} ({:.2} MB total, {:.2} MB downloaded in {:.2}s, 0 HF safetensors{})",
        if is_lite { "lightweight DPF-PIR" } else { "thin" },
        model_id,
        total_bytes as f64 / 1e6,
        downloaded_bytes as f64 / 1e6,
        t0.elapsed().as_secs_f64(),
        if is_lite { ", 0 B embed_tokens" } else { "" }
    );

    latent0::model::load_client_model_from_files(
        model_id,
        latent0::model::ModelFiles {
            config,
            weight_files: vec![weights.clone()],
            weights,
            tokenizer,
        },
    )
}

fn planned_shard_reads(v: &Verified, range: Option<(usize, usize)>) -> Result<Vec<String>> {
    let b = &v.m.body;
    let nl = b.architecture.num_layers as usize;
    let (ra, rb) = range.unwrap_or((0, nl + 1));
    anyhow::ensure!(ra < rb && rb <= nl + 1, "bad piece");
    let lend = rb.min(nl);
    let mut out = Vec::new();
    let mut push_group = |names: &[String]| {
        let want: std::collections::HashSet<&String> = names.iter().collect();
        for s in &b.shards {
            if s.regions.iter().any(|r| want.contains(&r.tensor)) {
                out.push(s.shard_digest.clone());
            }
        }
    };
    for layer in ra..lend {
        let names: Vec<String> = b
            .tensors
            .iter()
            .filter(|t| t.layer as usize == layer && layer < nl)
            .map(|t| t.name.clone())
            .collect();
        push_group(&names);
    }
    if b.kernel.fused_rounds && lend < nl && ra < lend {
        let names: Vec<String> = b
            .tensors
            .iter()
            .filter(|t| t.layer as usize == lend && t.index == 0)
            .map(|t| t.name.clone())
            .collect();
        push_group(&names);
    }
    if rb == nl + 1 {
        push_group(&["lm_head".to_string()]);
    }
    Ok(out)
}

/// Stream verified kernel matrices for the client verifier.
///
/// If all required shards already exist locally in `store.origin/shards/`, reads directly from
/// disk (fast path for local tests/labs). Otherwise streams shards over HTTPS from
/// `LATENT0_CDN_URL` with a bounded parallel prefetch pool (~256 MB RAM) and **zero bytes
/// persisted to client disk** — every shard payload and assembled tensor is still fully checked
/// against the Ed25519-signed manifest inside `stream_kernel`.
pub fn stream_kernel_for_client(
    store: &Store,
    v: &Verified,
    range: Option<(usize, usize)>,
    f: impl FnMut(usize, Vec<QMatrix>) -> Result<()>,
) -> Result<()> {
    let calls = planned_shard_reads(v, range)?;
    let mut use_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut unique_order: Vec<(String, String, u64, String)> = Vec::new();
    let mut all_local = true;

    for d in &calls {
        let entry = use_counts.entry(d.clone()).or_insert(0);
        *entry += 1;
        if *entry == 1 {
            let shard_ix = *v
                .shard_ix
                .get(d)
                .ok_or_else(|| anyhow::anyhow!("unknown shard {d}"))?;
            let s = &v.m.body.shards[shard_ix];
            let shard_hex = hex(&parse_digest(d)?);
            if all_local && !store.origin.join("shards").join(&shard_hex).is_file() {
                all_local = false;
            }
            unique_order.push((d.clone(), shard_hex, s.payload_bytes, s.operation.clone()));
        }
    }

    if all_local {
        return stream_kernel(v, range, |d| read_store_payload_unhashed(store, v, d), f);
    }

    let cdn_base = http_cdn_base(store).ok_or_else(|| {
        anyhow::anyhow!(
            "registry shards missing locally and LATENT0_CDN_URL is not an http(s) URL"
        )
    })?;
    let total_stream_bytes: u64 = unique_order.iter().map(|(_, _, b, _)| *b).sum();
    let n_shards = unique_order.len();
    let persist_shards = std::env::var("LATENT0_VERIFIER_CACHE_SHARDS")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if persist_shards {
        std::fs::create_dir_all(store.origin.join("shards"))?;
    }
    eprintln!(
        "verifier stream: {} HTTP prefetch of {} shard(s) ({:.1} MB) from {}",
        if persist_shards { "persistent-NVMe-cached" } else { "zero-disk" },
        n_shards,
        total_stream_bytes as f64 / 1e6,
        cdn_base
    );

    let max_shard_bytes = unique_order
        .iter()
        .map(|(_, _, b, _)| *b)
        .max()
        .unwrap_or(64 << 20)
        .max(1);
    let avail_ram = latent0_verify::meminfo("MemAvailable:");
    let default_workers = if avail_ram > 0 {
        // Keep in-flight + buffered shards (~2 * workers * max_shard_bytes) within 1/3 of free RAM
        // so low-RAM hosts (e.g. 2 GiB VMs streaming 360M/1.5B/7B shards) never OOM-kill.
        ((avail_ram / 3) / max_shard_bytes.saturating_mul(2).max(1)).clamp(1, 8) as usize
    } else {
        8
    };
    let workers = std::env::var("LATENT0_CLIENT_STREAM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_workers)
        .clamp(1, 16)
        .min(n_shards.max(1));

    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let abort = std::sync::atomic::AtomicBool::new(false);
    let done_shards = std::sync::atomic::AtomicUsize::new(0);
    let done_bytes = std::sync::atomic::AtomicU64::new(0);
    let last_log_ms = std::sync::atomic::AtomicU64::new(0);
    let t_stream = std::time::Instant::now();
    let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<Result<(String, Vec<u8>)>>(workers.max(1));

    std::thread::scope(|sc| {
        for _ in 0..workers {
            let tx = res_tx.clone();
            let unique_ref = &unique_order;
            let next_ref = &next_job;
            let abort_ref = &abort;
            let done_shards_ref = &done_shards;
            let done_bytes_ref = &done_bytes;
            let last_log_ref = &last_log_ms;
            let base_ref = cdn_base.as_str();
            let origin_shards = store.origin.join("shards");
            sc.spawn(move || {
                let agent = http_agent();
                loop {
                    if abort_ref.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= unique_ref.len() {
                        break;
                    }
                    let (ref d, ref shard_hex, expected_bytes, ref op) = unique_ref[idx];
                    let local_path = origin_shards.join(shard_hex);
                    let from_disk = local_path.is_file();
                    let fetched = if from_disk {
                        std::fs::read(&local_path).map_err(anyhow::Error::from)
                    } else {
                        let url = format!("{base_ref}/shards/{shard_hex}");
                        http_get_bytes(&agent, &url)
                    }
                    .and_then(|b| {
                        anyhow::ensure!(
                            b.len() as u64 == expected_bytes,
                            "streamed shard {} has {} bytes, expected {}",
                            op,
                            b.len(),
                            expected_bytes
                        );
                        if persist_shards && !from_disk {
                            // Verify exact SHA-256 against signed manifest before persisting onto
                            // dedicated verifier SSD/NVMe storage so future 16-32 set refills
                            // incur 0 CDN egress.
                            anyhow::ensure!(
                                digest_str(&b) == *d,
                                "streamed shard {} failed SHA-256 verification before caching",
                                op
                            );
                            let _ = write_atomic(&local_path, &b);
                        }
                        let s_done = done_shards_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        let b_done = done_bytes_ref.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed) + b.len() as u64;
                        if total_stream_bytes >= 100_000_000 {
                            let elapsed_ms = t_stream.elapsed().as_millis() as u64;
                            let prev = last_log_ref.load(std::sync::atomic::Ordering::Relaxed);
                            if s_done == n_shards || elapsed_ms.saturating_sub(prev) >= 3000 {
                                if last_log_ref
                                    .compare_exchange(prev, elapsed_ms, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed)
                                    .is_ok()
                                    || s_done == n_shards
                                {
                                    let mbps = b_done as f64 / 1e6 / (elapsed_ms.max(1) as f64 / 1000.0);
                                    eprintln!(
                                        "verifier stream: {s_done}/{n_shards} shards ({:.2} / {:.2} GB, {:.1} MB/s)",
                                        b_done as f64 / 1e9,
                                        total_stream_bytes as f64 / 1e9,
                                        mbps
                                    );
                                }
                            }
                        }
                        Ok((d.clone(), b))
                    });
                    if tx.send(fetched).is_err() {
                        break;
                    }
                }
            });
        }
        drop(res_tx);

        let mut ready: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        let mut pinned: std::collections::HashMap<String, (Vec<u8>, usize)> = std::collections::HashMap::new();
        let fallback_agent = http_agent();

        let stream_res = stream_kernel(
            v,
            range,
            |d| {
                if let Some((buf, rem)) = pinned.remove(d) {
                    if rem > 1 {
                        pinned.insert(d.to_string(), (buf.clone(), rem - 1));
                    }
                    return Ok(buf);
                }
                let bytes = if let Some(buf) = ready.remove(d) {
                    buf
                } else {
                    loop {
                        match res_rx.recv() {
                            Ok(Ok((got_d, buf))) => {
                                if got_d == d {
                                    break buf;
                                }
                                ready.insert(got_d, buf);
                            }
                            Ok(Err(e)) => return Err(e),
                            Err(_) => {
                                // Unexpected shard not in planned sequence: fetch synchronously
                                let shard_hex = hex(&parse_digest(d)?);
                                let url = format!("{cdn_base}/shards/{shard_hex}");
                                break http_get_bytes(&fallback_agent, &url)?;
                            }
                        }
                    }
                };
                let uses = use_counts.get(d).copied().unwrap_or(1);
                if uses > 1 {
                    pinned.insert(d.to_string(), (bytes.clone(), uses - 1));
                }
                Ok(bytes)
            },
            f,
        );

        abort.store(true, std::sync::atomic::Ordering::Relaxed);
        drop(res_rx);
        stream_res
    })
}

/// True for routed MoE expert shards (`layers.L.experts[e0..e1]` or MoE `gu`/`down` shards,
/// excluding always-active `.expert.shared` and dense prefix layers `< dense_layers`).
pub fn is_routed_expert_shard(s: &ShardMeta) -> bool {
    if s.operation.ends_with(".expert.shared") {
        return false;
    }
    s.operation.contains(".experts[") || s.operation.contains(".expert.")
}

fn is_routed_expert_shard_for_moe(s: &ShardMeta, moe: latent0::model::Moe) -> bool {
    if s.operation.ends_with(".expert.shared") {
        return false;
    }
    if s.operation.contains(".experts[") || s.operation.contains(".expert.") {
        return true;
    }
    !s.regions.is_empty()
        && s.regions.iter().all(|r| {
            if !r.tensor.ends_with(".gu") && !r.tensor.ends_with(".down") {
                return false;
            }
            r.tensor
                .split('.')
                .nth(1)
                .and_then(|x| x.parse::<usize>().ok())
                .is_some_and(|l| l >= moe.dense_layers)
        })
}

/// One layer delivered by [`stream_backbone_for_client`]: full dense tensors for dense prefix
/// layers / `lm_head`, or backbone-only (`qkv`, `o`, optional `.expert.shared`) for MoE layers.
pub enum BackboneLayer {
    Dense(Vec<QMatrix>),
    Moe {
        qkv: QMatrix,
        o: QMatrix,
        gu_rows: usize,
        gu_cols: usize,
        down_rows: usize,
        down_cols: usize,
        shared_regions: Vec<(String, [usize; 2], [usize; 2], QMatrix)>,
    },
}

fn decode_shard_regions_verified(
    v: &Verified,
    s: &ShardMeta,
    bytes: &[u8],
) -> Result<Vec<(String, [usize; 2], [usize; 2], QMatrix)>> {
    anyhow::ensure!(
        bytes.len() as u64 == s.payload_bytes,
        "shard {} size mismatch ({} vs {})",
        s.operation,
        bytes.len(),
        s.payload_bytes
    );
    anyhow::ensure!(
        latent0_registry::verify_payload(&s.payload_digest, bytes),
        "shard {} failed payload digest verification",
        s.operation
    );
    let mut out = Vec::with_capacity(s.regions.len());
    let mut pos = 0usize;
    for r in &s.regions {
        let t = &v.m.body.tensors[v.tensor_ix[&r.tensor]];
        let (r0, r1, c0, c1) = (
            r.rows[0] as usize,
            r.rows[1] as usize,
            r.cols[0] as usize,
            r.cols[1] as usize,
        );
        let (rows, cols) = (r1 - r0, c1 - c0);
        let q = if t.dtype == "q4_g32" {
            let need = latent0_kernel::q4::q4_region_payload_bytes(rows, cols);
            anyhow::ensure!(pos + need <= bytes.len(), "q4_g32 region truncated");
            let (q4m, rf) =
                latent0_kernel::Q4Matrix::from_region_bytes(rows, cols, &bytes[pos..pos + need])?;
            pos += need;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16: Default::default(),
                q4: Some(q4m),
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|x| x as i32),
                accel: Default::default(),
            }
        } else if t.dtype == "i16" {
            let rf: Vec<i32> = (0..rows)
                .map(|i| i32::from_le_bytes(bytes[pos + 4 * i..pos + 4 * i + 4].try_into().unwrap()))
                .collect();
            pos += 4 * rows;
            let w16: Vec<i16> = bytes[pos..pos + 2 * rows * cols]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += 2 * rows * cols;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16: latent0_kernel::W16::Owned(w16),
                q4: None,
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|x| x as i32),
                accel: Default::default(),
            }
        } else if t.dtype == "i32" {
            let w: Vec<i32> = bytes[pos..pos + 4 * rows * cols]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += 4 * rows * cols;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w,
                w16: Default::default(),
                q4: None,
                row_frac: None,
                align_delta: None,
                accel: Default::default(),
            }
        } else {
            anyhow::bail!("unsupported tensor dtype {}", t.dtype);
        };
        out.push((r.tensor.clone(), [r0, r1], [c0, c1], q));
    }
    anyhow::ensure!(pos == bytes.len(), "shard {} trailing bytes", s.operation);
    Ok(out)
}

fn fetch_one_shard_bytes(store: &Store, v: &Verified, d: &str) -> Result<Vec<u8>> {
    let s = &v.m.body.shards[*v
        .shard_ix
        .get(d)
        .ok_or_else(|| anyhow::anyhow!("unknown shard {d}"))?];
    let shard_hex = hex(&parse_digest(d)?);
    let local_path = store.origin.join("shards").join(&shard_hex);
    let buf = if local_path.is_file() {
        std::fs::read(&local_path)?
    } else {
        let cdn_base = http_cdn_base(store).ok_or_else(|| {
            anyhow::anyhow!("shard {d} missing locally and LATENT0_CDN_URL is not http(s)")
        })?;
        let url = format!("{cdn_base}/shards/{shard_hex}");
        http_get_bytes(&http_agent(), &url)?
    };
    anyhow::ensure!(
        buf.len() as u64 == s.payload_bytes,
        "fetched shard {} has {} bytes, expected {}",
        s.operation,
        buf.len(),
        s.payload_bytes
    );
    Ok(buf)
}

/// Stream ONLY backbone shards (`qkv`, `o`, `lm_head`, dense prefix layers, and `.expert.shared`)
/// for lazy MoE verifier Freivalds preparation — skipping all routed MoE expert shards (~95% of
/// total model bytes on 30B/106B MoE models!). Every streamed shard is verified against the
/// Ed25519-signed manifest with zero weight bytes persisted to client disk.
pub fn stream_backbone_for_client(
    store: &Store,
    v: &Verified,
    moe: latent0::model::Moe,
    mut f: impl FnMut(usize, BackboneLayer) -> Result<()>,
) -> Result<()> {
    let b = &v.m.body;
    let nl = b.architecture.num_layers as usize;

    // Collect backbone shards in layer order (skipping routed MoE experts!).
    let mut backbone_shards: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut skipped_shards = 0usize;
    let mut skipped_bytes = 0u64;
    for s in &b.shards {
        if is_routed_expert_shard_for_moe(s, moe) {
            skipped_shards += 1;
            skipped_bytes += s.payload_bytes;
        } else if seen.insert(s.shard_digest.clone()) {
            backbone_shards.push(s.shard_digest.clone());
        }
    }
    let backbone_bytes: u64 = backbone_shards
        .iter()
        .map(|d| b.shards[v.shard_ix[d]].payload_bytes)
        .sum();
    let all_local = backbone_shards.iter().all(|d| {
        parse_digest(d)
            .map(|h| store.origin.join("shards").join(hex(&h)).is_file())
            .unwrap_or(false)
    });
    if !all_local {
        let cdn_base = http_cdn_base(store).unwrap_or_default();
        eprintln!(
            "verifier stream (lazy MoE): zero-disk HTTP prefetch of {} backbone shard(s) ({:.1} MB) from {} (skipping {} routed expert shards = {:.1} MB!)",
            backbone_shards.len(),
            backbone_bytes as f64 / 1e6,
            cdn_base,
            skipped_shards,
            skipped_bytes as f64 / 1e6
        );
    }

    // Continuously prefetch all backbone shards in parallel across 8 threads into a bounded
    // `sync_channel` (overlapping layer l+1 HTTP streaming with layer l assembly & r^T W!).
    let max_backbone_shard_bytes = backbone_shards
        .iter()
        .map(|d| b.shards[v.shard_ix[d]].payload_bytes)
        .max()
        .unwrap_or(64 << 20)
        .max(1);
    let avail_ram = latent0_verify::meminfo("MemAvailable:");
    let default_threads = if avail_ram > 0 {
        ((avail_ram / 3) / max_backbone_shard_bytes.saturating_mul(3).max(1)).clamp(1, 12) as usize
    } else {
        12
    };
    let n_threads = std::env::var("LATENT0_CLIENT_STREAM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_threads)
        .clamp(1, 24)
        .min(backbone_shards.len().max(1));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let abort = std::sync::atomic::AtomicBool::new(false);
    let chan_cap = if avail_ram > 0 && avail_ram < (4u64 << 30) {
        n_threads.max(1)
    } else {
        (n_threads * 2).max(1)
    };
    let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<Result<(String, Vec<u8>)>>(chan_cap);

    std::thread::scope(|sc| {
        if !all_local {
            for _ in 0..n_threads {
                let tx = res_tx.clone();
                let list_ref = backbone_shards.as_slice();
                let next_ref = &next_idx;
                let abort_ref = &abort;
                sc.spawn(move || loop {
                    if abort_ref.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= list_ref.len() {
                        break;
                    }
                    let d = &list_ref[idx];
                    let res = fetch_one_shard_bytes(store, v, d).map(|b| (d.clone(), b));
                    if tx.send(res).is_err() {
                        break;
                    }
                });
            }
        }
        drop(res_tx);

        let mut ready: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        let mut take_shard = |d: &str| -> Result<Vec<u8>> {
            if all_local {
                return fetch_one_shard_bytes(store, v, d);
            }
            if let Some(buf) = ready.remove(d) {
                return Ok(buf);
            }
            loop {
                match res_rx.recv() {
                    Ok(Ok((got_d, buf))) => {
                        if got_d == d {
                            return Ok(buf);
                        }
                        ready.insert(got_d, buf);
                    }
                    Ok(Err(e)) => return Err(e),
                    Err(_) => return fetch_one_shard_bytes(store, v, d),
                }
            }
        };

        let loop_res: Result<()> = (|| {
            for layer in 0..=nl {
                if layer < nl && layer >= moe.dense_layers {
                    let qkv_name = format!("layers.{layer}.qkv");
                    let o_name = format!("layers.{layer}.o");
                    let gu_name = format!("layers.{layer}.gu");
                    let dn_name = format!("layers.{layer}.down");
                    let t_gu = &b.tensors[v.tensor_ix[&gu_name]];
                    let t_dn = &b.tensors[v.tensor_ix[&dn_name]];

                    let mut layer_digests: Vec<String> = Vec::new();
                    let mut shared_digests: Vec<String> = Vec::new();
                    for s in &b.shards {
                        let touches_attn = s
                            .regions
                            .iter()
                            .any(|r| r.tensor == qkv_name || r.tensor == o_name);
                        let is_shared = s.operation == format!("layers.{layer}.expert.shared");
                        if touches_attn {
                            layer_digests.push(s.shard_digest.clone());
                        }
                        if is_shared {
                            layer_digests.push(s.shard_digest.clone());
                            shared_digests.push(s.shard_digest.clone());
                        }
                    }
                    let mut fetched: std::collections::HashMap<String, Vec<u8>> =
                        std::collections::HashMap::new();
                    for d in &layer_digests {
                        if !fetched.contains_key(d) {
                            fetched.insert(d.clone(), take_shard(d)?);
                        }
                    }
                    let mut assembled = assemble(v, &[qkv_name.clone(), o_name.clone()], |d| {
                        fetched
                            .get(d)
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("missing prefetched shard {d}"))
                    })?;
                    let qkv = assembled
                        .remove(&qkv_name)
                        .ok_or_else(|| anyhow::anyhow!("missing {qkv_name}"))?;
                    let o = assembled
                        .remove(&o_name)
                        .ok_or_else(|| anyhow::anyhow!("missing {o_name}"))?;

                    let mut shared_regions = Vec::new();
                    for sd in &shared_digests {
                        let s = &b.shards[v.shard_ix[sd]];
                        let bytes = fetched
                            .get(sd)
                            .ok_or_else(|| anyhow::anyhow!("missing shared shard {sd}"))?;
                        shared_regions.extend(decode_shard_regions_verified(v, s, bytes)?);
                    }
                    f(
                        layer,
                        BackboneLayer::Moe {
                            qkv,
                            o,
                            gu_rows: t_gu.rows as usize,
                            gu_cols: t_gu.cols as usize,
                            down_rows: t_dn.rows as usize,
                            down_cols: t_dn.cols as usize,
                            shared_regions,
                        },
                    )?;
                } else {
                    let names: Vec<String> = if layer < nl {
                        b.tensors
                            .iter()
                            .filter(|t| t.layer as usize == layer)
                            .map(|t| t.name.clone())
                            .collect()
                    } else {
                        vec!["lm_head".to_string()]
                    };
                    let want: std::collections::HashSet<&String> = names.iter().collect();
                    let layer_digests: Vec<String> = b
                        .shards
                        .iter()
                        .filter(|s| s.regions.iter().any(|r| want.contains(&r.tensor)))
                        .map(|s| s.shard_digest.clone())
                        .collect();
                    let mut fetched: std::collections::HashMap<String, Vec<u8>> =
                        std::collections::HashMap::new();
                    for d in &layer_digests {
                        if !fetched.contains_key(d) {
                            fetched.insert(d.clone(), take_shard(d)?);
                        }
                    }
                    let mut assembled = assemble(v, &names, |d| {
                        fetched
                            .get(d)
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("missing prefetched shard {d}"))
                    })?;
                    let mut idx: Vec<(usize, String)> = names
                        .iter()
                        .map(|n| (b.tensors[v.tensor_ix[n]].index as usize, n.clone()))
                        .collect();
                    idx.sort();
                    let mats: Vec<QMatrix> = idx
                        .into_iter()
                        .map(|(_, n)| assembled.remove(&n).unwrap())
                        .collect();
                    f(layer, BackboneLayer::Dense(mats))?;
                }
            }
            Ok(())
        })();

        abort.store(true, std::sync::atomic::Ordering::Relaxed);
        drop(res_rx);
        loop_res
    })
}

/// Lazily stream and cryptographically verify ONLY the shards overlapping `experts` for `layer`
/// (in parallel over pooled keep-alive HTTP or local store, zero bytes written to client disk).
/// Returns decoded verified `(tensor_name, rows, cols, QMatrix)` regions so the caller can compute
/// BOTH `v_gu(l, e)` and `v_down(l, e)` in one pass per expert shard.
pub fn stream_moe_expert_regions(
    store: &Store,
    v: &Verified,
    layer: usize,
    experts: &[usize],
    moe: latent0::model::Moe,
) -> Result<Vec<(String, [usize; 2], [usize; 2], QMatrix)>> {
    if experts.is_empty() {
        return Ok(Vec::new());
    }
    let b = &v.m.body;
    let gu_name = format!("layers.{layer}.gu");
    let dn_name = format!("layers.{layer}.down");
    let t_gu = &b.tensors[v.tensor_ix[&gu_name]];
    let half_gu = (t_gu.rows as usize) / 2;
    let ei = moe.expert_inter;

    let mut shard_digests: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for s in &b.shards {
        let hits = s.regions.iter().any(|r| {
            if r.tensor == gu_name {
                let (r0, r1) = (r.rows[0] as usize, r.rows[1] as usize);
                experts.iter().any(|&e| {
                    let (ga, gb) = (e * ei, (e + 1) * ei);
                    let (ua, ub) = (half_gu + e * ei, half_gu + (e + 1) * ei);
                    (ga < r1 && r0 < gb) || (ua < r1 && r0 < ub)
                })
            } else if r.tensor == dn_name {
                let (c0, c1) = (r.cols[0] as usize, r.cols[1] as usize);
                experts.iter().any(|&e| {
                    let (ca, cb) = (e * ei, (e + 1) * ei);
                    ca < c1 && c0 < cb
                })
            } else {
                false
            }
        });
        if hits && seen.insert(s.shard_digest.clone()) {
            shard_digests.push(s.shard_digest.clone());
        }
    }

    if shard_digests.is_empty() {
        return Ok(Vec::new());
    }

    let n_threads = shard_digests.len().min(16);
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<Vec<(String, [usize; 2], [usize; 2], QMatrix)>>>>> =
        (0..shard_digests.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
    let d_ref = shard_digests.as_slice();
    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            sc.spawn(|| loop {
                let idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= d_ref.len() {
                    break;
                }
                let d = &d_ref[idx];
                let res = fetch_one_shard_bytes(store, v, d).and_then(|bytes| {
                    let s = &b.shards[v.shard_ix[d]];
                    decode_shard_regions_verified(v, s, &bytes)
                });
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });

    let mut out = Vec::new();
    for slot in slots {
        let regs = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| anyhow::anyhow!("lazy MoE verifier shard slot empty"))??;
        out.extend(regs);
    }
    Ok(out)
}

/// Fetch and cryptographically verify ONLY the `lm_head` `q4_g32` shards from the registry/CDN
/// (used when warm fvpool metadata skipped full backbone streaming and we still want client-side
/// `Q4LocalHead` for `-1` round/pass + native MTP drafting).
pub fn load_verified_lm_head_for_client(
    store: &Store,
    v: &Verified,
) -> Result<Option<crate::full::Q4LocalHead>> {
    let Some(&ti) = v.tensor_ix.get("lm_head") else {
        return Ok(None);
    };
    if !matches!(v.m.body.tensors[ti].dtype.as_str(), "q4_g32" | "i16") {
        return Ok(None);
    }
    let names = vec!["lm_head".to_string()];
    let shards: Vec<String> = v
        .m
        .body
        .shards
        .iter()
        .filter(|s| s.regions.iter().any(|r| r.tensor == "lm_head"))
        .map(|s| s.shard_digest.clone())
        .collect();
    if shards.is_empty() {
        return Ok(None);
    }
    let n_threads = shards.len().min(8);
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<(String, Vec<u8>)>>>> = (0..shards.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let s_ref = shards.as_slice();
    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            sc.spawn(|| loop {
                let idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= s_ref.len() {
                    break;
                }
                let d = &s_ref[idx];
                let res = fetch_one_shard_bytes(store, v, d).map(|b| (d.clone(), b));
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    let mut fetched: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
    for slot in slots {
        let (d, b) = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| anyhow::anyhow!("lm_head shard slot empty"))??;
        fetched.insert(d, b);
    }
    let mut assembled = assemble(v, &names, |d| {
        fetched
            .get(d)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing lm_head shard {d}"))
    })?;
    let Some(mut qm) = assembled.remove("lm_head") else {
        return Ok(None);
    };
    Ok(crate::full::Q4LocalHead::from_qmatrix(
        &mut qm,
        v.m.body.kernel.norms_folded,
    ))
}
