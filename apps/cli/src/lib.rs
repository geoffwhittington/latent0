pub mod pkshard_api;
pub mod server;

use anyhow::{bail, ensure, Context, Result};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Nonce};
use axum::extract::State as HttpState;
use axum::http::{HeaderMap as HttpHeaders, StatusCode as HttpStatus};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json as HttpJson, Router};
use chrono::{Datelike, Local, NaiveTime, Weekday};
use clap::{Args, Subcommand};
use futures_util::StreamExt;
use latent0_proto::noise::NoiseIdentity;
use serde::{Deserialize, Serialize};
use rand::RngCore;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use zeroize::Zeroize;
use zeroize::Zeroizing;

#[derive(Clone, Debug, Subcommand)]
pub enum WorkerCommand {
    /// Create the worker identity and a starter TOML config.
    Init(InitArgs),
    /// View or change resource limits, schedules, and smart mode.
    Config(ConfigArgs),
    /// Register configured worker limits and schedule with the coordinator API.
    Register(ConfigPathArgs),
    /// Show the worker's latest coordinator status and configured policy.
    Status(ConfigPathArgs),
    /// List registered workers and their relay connectivity.
    List(ConfigPathArgs),
    /// Run the verified worker host in the foreground under its schedule and resource caps.
    Run(ConfigPathArgs),
}

#[derive(Clone, Debug, Subcommand)]
pub enum AuthCommand {
    /// Create an account, a login token, a contributor-link token and an API token.
    Signup {
        #[arg(long, default_value = "http://127.0.0.1:8788")]
        api_url: String,
    },
    /// Log in with a user token previously issued by `auth signup`.
    Login {
        token: String,
        #[arg(long, default_value = "http://127.0.0.1:8788")]
        api_url: String,
    },
    /// Save an additional contributor token for linking another worker.
    LinkContributor { token: String },
    /// Create another scoped contributor token.
    NewContributorToken { label: String },
    /// Create another OpenAI/API token.
    NewApiToken { label: String },
    /// Show the logged-in account and locally linked token counts.
    Status,
}

#[derive(Clone, Debug, Subcommand)]
pub enum LocalApiCommand {
    /// Serve local OpenAI-compatible endpoints using this account's registered workers.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8790")]
        bind: String,
    },
    /// Submit a prompt encrypted end-to-end; the account API stores ciphertext only.
    Submit {
        /// Prompt text. If omitted, read the prompt from stdin.
        prompt: Option<String>,
        #[arg(long, default_value_t = 8)]
        max_tokens: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AccountProfile {
    api_url: String,
    user_id: String,
    user_token: String,
    contributor_tokens: Vec<String>,
    api_tokens: Vec<String>,
    #[serde(default)]
    client_key: String,
}

impl Drop for AccountProfile {
    fn drop(&mut self) {
        self.client_key.zeroize();
        self.user_token.zeroize();
        for token in &mut self.contributor_tokens {
            token.zeroize();
        }
        for token in &mut self.api_tokens {
            token.zeroize();
        }
    }
}

#[derive(Deserialize)]
struct CreatedAccount {
    user_id: String,
    user_token: String,
    contributor_token: String,
    api_token: String,
}

#[derive(Deserialize, Serialize)]
struct CreatedToken {
    token_id: String,
    token: String,
    label: String,
}

pub fn run_auth(command: AuthCommand) -> Result<()> {
    match command {
        AuthCommand::Signup { api_url } => {
            validate_coordinator_url(&api_url)?;
            let url = format!("{}/v1/users", api_url.trim_end_matches('/'));
            let created: CreatedAccount = unauthed_post(&url, serde_json::json!({}))?;
            let profile = AccountProfile {
                api_url,
                user_id: created.user_id.clone(),
                user_token: created.user_token,
                contributor_tokens: vec![created.contributor_token],
                api_tokens: vec![created.api_token],
                client_key: new_client_key(),
            };
            save_account(&profile)?;
            println!(
                "Created account {} and saved credentials to {}",
                profile.user_id,
                account_path().display()
            );
            println!("Save these credentials for linking additional clients; each is shown once:");
            println!("Login token: {}", profile.user_token);
            println!("First contributor token: {}", profile.contributor_tokens[0]);
            println!("First API token: {}", profile.api_tokens[0]);
            Ok(())
        }
        AuthCommand::Login { token, api_url } => {
            validate_coordinator_url(&api_url)?;
            let me: serde_json::Value = api_request(
                &token,
                "get",
                &format!("{}/v1/me", api_url.trim_end_matches('/')),
                None,
            )?;
            let user_id = me["user_id"]
                .as_str()
                .context("account API response lacks user id")?
                .to_owned();
            let profile = AccountProfile {
                api_url,
                user_id,
                user_token: token,
                contributor_tokens: Vec::new(),
                api_tokens: Vec::new(),
                client_key: new_client_key(),
            };
            save_account(&profile)?;
            println!("Logged in as {}. Use `latent0 auth link-contributor TOKEN` to link a contributor token.", profile.user_id);
            Ok(())
        }
        AuthCommand::LinkContributor { token } => {
            let mut profile = load_account()?;
            ensure!(
                token.starts_with("l0_contributor_"),
                "expected a Latent0 contributor token"
            );
            if !profile.contributor_tokens.contains(&token) {
                profile.contributor_tokens.push(token);
            }
            save_account(&profile)?;
            println!("Contributor token linked to local CLI profile.");
            Ok(())
        }
        AuthCommand::NewContributorToken { label } => {
            let mut profile = load_account()?;
            let created: CreatedToken = api_request(
                &profile.user_token,
                "post",
                &format!("{}/v1/contributor-tokens", profile.api_url),
                Some(serde_json::json!({"label":label})),
            )?;
            profile.contributor_tokens.push(created.token.clone());
            save_account(&profile)?;
            println!("Contributor token created and saved: {}", created.token);
            Ok(())
        }
        AuthCommand::NewApiToken { label } => {
            let mut profile = load_account()?;
            let created: CreatedToken = api_request(
                &profile.user_token,
                "post",
                &format!("{}/v1/api-tokens", profile.api_url),
                Some(serde_json::json!({"label":label})),
            )?;
            profile.api_tokens.push(created.token.clone());
            save_account(&profile)?;
            println!("API token created and saved: {}", created.token);
            Ok(())
        }
        AuthCommand::Status => {
            let profile = load_account()?;
            println!(
                "Account: {}\nAPI: {}\nContributor tokens: {}\nAPI tokens: {}",
                profile.user_id,
                profile.api_url,
                profile.contributor_tokens.len(),
                profile.api_tokens.len()
            );
            Ok(())
        }
    }
}

fn account_path() -> PathBuf {
    config_dir().join("account.json")
}

fn load_account() -> Result<AccountProfile> {
    let path = account_path();
    let contents = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "read account profile {}; run `latent0 auth login`",
            path.display()
        )
    })?;
    let mut profile: AccountProfile =
        serde_json::from_str(&contents).context("parse account profile")?;
    validate_coordinator_url(&profile.api_url)?;
    if profile.client_key.is_empty() {
        profile.client_key = new_client_key();
        save_account(&profile).context("upgrade local account profile with a private client key")?;
    }
    Ok(profile)
}

fn new_client_key() -> String {
    let mut key = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut key);
    let encoded = hex(&key);
    key.zeroize();
    encoded
}

fn save_account(profile: &AccountProfile) -> Result<()> {
    let path = account_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("json.tmp");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    use std::io::Write;
    let mut file = options.open(&temp)?;
    file.write_all(&serde_json::to_vec_pretty(profile)?)?;
    file.sync_all()?;
    std::fs::rename(temp, path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(account_path(), std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

pub fn run_local_api(command: LocalApiCommand) -> Result<()> {
    match command {
        LocalApiCommand::Serve { bind } => serve_local_api(&bind),
        LocalApiCommand::Submit { prompt, max_tokens } => {
            let prompt = Zeroizing::new(match prompt {
                Some(prompt) => prompt,
                None => {
                    use std::io::Read;
                    let mut prompt = String::new();
                    std::io::stdin().read_to_string(&mut prompt)?;
                    prompt
                }
            });
            ensure!(!prompt.trim().is_empty(), "prompt text or stdin is required");
            submit_private_prompt(prompt.as_str(), max_tokens)
        }
    }
}

#[derive(Clone)]
struct LocalApiState {
    profile: AccountProfile,
    coordinator_url: String,
}

#[derive(Deserialize)]
struct LocalChatMessage {
    role: String,
    content: serde_json::Value,
}

struct LocalCompletion {
    generated: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    prefill_wall_s: f64,
    per_generated_token_wall_s: Vec<f64>,
    round_trips: u64,
    bytes_up: u64,
    bytes_down: u64,
}

#[derive(Deserialize)]
struct ClaimedPrivateTask {
    task_id: String,
    workers: Vec<serde_json::Value>,
}

#[derive(Serialize)]
struct PrivatePrompt<'a> {
    model: &'static str,
    prompt: &'a str,
    max_tokens: usize,
}

fn serve_local_api(bind: &str) -> Result<()> {
    let address: std::net::SocketAddr = bind.parse().context("local API bind must be HOST:PORT")?;
    ensure!(
        address.ip().is_loopback(),
        "local API binds must use a loopback address"
    );
    let profile = load_account()?;
    ensure!(
        !profile.api_tokens.is_empty(),
        "no API key saved; run `latent0 auth new-api-token LABEL`"
    );
    let worker_config_path = default_config_path();
    let default_coordinator_url = if worker_config_path.exists() {
        load_config(&worker_config_path)?.api_url
    } else {
        WorkerConfig::default().api_url
    };
    let coordinator_url = std::env::var("LATENT0_COORDINATOR_URL")
        .unwrap_or(default_coordinator_url);
    let state = LocalApiState {
        profile,
        coordinator_url,
    };
    let router = Router::new()
        .route(
            "/health",
            get(|| async { HttpJson(serde_json::json!({"status":"ok"})) }),
        )
        .route("/v1/models", get(local_models))
        .route("/v1/chat/completions", post(local_chat_completion))
        .with_state(state);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await?;
        eprintln!("Latent0 local OpenAI API listening on http://{address}");
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok::<(), anyhow::Error>(())
    })
}

async fn local_models(
    HttpState(state): HttpState<LocalApiState>,
    headers: HttpHeaders,
) -> Response {
    if !valid_local_api_key(&state, &headers) {
        return openai_error(HttpStatus::UNAUTHORIZED, "invalid API key");
    }
    HttpJson(serde_json::json!({"object":"list","data":[{"id":"HuggingFaceTB/SmolLM2-135M-Instruct","object":"model","owned_by":"latent0"}]})).into_response()
}

async fn local_chat_completion(
    HttpState(state): HttpState<LocalApiState>,
    headers: HttpHeaders,
    HttpJson(body): HttpJson<serde_json::Value>,
) -> Response {
    if !valid_local_api_key(&state, &headers) {
        return openai_error(HttpStatus::UNAUTHORIZED, "invalid API key");
    }
    if body["stream"].as_bool().unwrap_or(false) {
        return openai_error(
            HttpStatus::NOT_IMPLEMENTED,
            "streaming is not available on the local CLI endpoint yet",
        );
    }
    if body.get("tools").is_some() || body.get("response_format").is_some() {
        return openai_error(
            HttpStatus::NOT_IMPLEMENTED,
            "tool calls and structured output are not available on the local CLI endpoint yet",
        );
    }
    if body["temperature"]
        .as_f64()
        .is_some_and(|temperature| temperature != 0.0)
    {
        return openai_error(
            HttpStatus::NOT_IMPLEMENTED,
            "the verified client currently uses greedy decoding (temperature 0)",
        );
    }
    let messages: Vec<LocalChatMessage> =
        match serde_json::from_value::<Vec<LocalChatMessage>>(body["messages"].clone()) {
            Ok(messages) if !messages.is_empty() => messages,
            _ => {
                return openai_error(
                    HttpStatus::BAD_REQUEST,
                    "messages must be a non-empty array of role/content messages",
                )
            }
        };
    let mut prompt = String::new();
    for message in messages {
        let Some(content) = message.content.as_str() else {
            return openai_error(
                HttpStatus::BAD_REQUEST,
                "only text message content is supported",
            );
        };
        prompt.push_str(&message.role);
        prompt.push_str(": ");
        prompt.push_str(content);
        prompt.push('\n');
    }
    let max_tokens = body["max_tokens"]
        .as_u64()
        .or_else(|| body["max_completion_tokens"].as_u64())
        .unwrap_or(8)
        .clamp(1, 128) as usize;
    let model = body["model"]
        .as_str()
        .unwrap_or("HuggingFaceTB/SmolLM2-135M-Instruct")
        .to_owned();
    let completion_state = state.clone();
    let inference_model = if model == "latent0-default" {
        "HuggingFaceTB/SmolLM2-135M-Instruct".to_owned()
    } else {
        model.clone()
    };
    let result = tokio::task::spawn_blocking(move || {
        local_generate(&completion_state, &prompt, &inference_model, max_tokens, None)
    })
    .await;
    match result {
        Ok(Ok(completion)) => HttpJson(serde_json::json!({
            "id":format!("chatcmpl-{}", chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()),
            "object":"chat.completion", "created":chrono::Utc::now().timestamp(), "model":model,
            "choices":[{"index":0,"message":{"role":"assistant","content":completion.generated},"finish_reason":if completion.completion_tokens >= max_tokens as u64 {"length"} else {"stop"}}],
            "usage":{"prompt_tokens":completion.prompt_tokens,"completion_tokens":completion.completion_tokens,"total_tokens":completion.prompt_tokens+completion.completion_tokens},
        })).into_response(),
        Ok(Err(error)) => openai_error(HttpStatus::SERVICE_UNAVAILABLE, &format!("private inference failed: {error:#}")),
        Err(error) => openai_error(HttpStatus::INTERNAL_SERVER_ERROR, &format!("inference task failed: {error}")),
    }
}

fn local_generate(
    state: &LocalApiState,
    prompt: &str,
    model: &str,
    max_tokens: usize,
    workers_override: Option<Vec<serde_json::Value>>,
) -> Result<LocalCompletion> {
    let inventory_workers = match workers_override {
        Some(workers) => workers,
        None => {
            let inventory: serde_json::Value = api_request(
                &state.profile.user_token,
                "get",
                &format!("{}/v1/workers", state.profile.api_url.trim_end_matches('/')),
                None,
            )?;
            inventory["data"]
                .as_array()
                .context("account API returned no worker list")?
                .clone()
        }
    };
    let workers = inventory_workers
        .iter()
        .filter(|worker| matches!(worker["state"].as_str(), Some("online" | "available")))
        .collect::<Vec<_>>();
    ensure!(
        workers.len() >= 2,
        "at least two online linked workers are required; found {}",
        workers.len()
    );
    let selected_workers = workers.iter().take(4).copied().collect::<Vec<_>>();
    let replacement_workers = workers
        .iter()
        .skip(selected_workers.len())
        .copied()
        .collect::<Vec<_>>();
    let shares = selected_workers.len();
    let threshold = (shares / 2).max(2).min(shares);
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN")
        .context("set LATENT0_COORDINATOR_TOKEN for verified worker sessions")?;
    let _ = token;
    let endpoint = |worker: &&serde_json::Value| {
        format!(
            "{}={}",
            worker["endpoint_url"].as_str().unwrap_or_default(),
            worker["public_key"].as_str().unwrap_or_default()
        )
    };
    // the verified client runs in this process (no helper executable)
    let public = prepared_client(model)?;
    // SAFETY: the same coordinator origin for every session of this process
    unsafe { std::env::set_var("LATENT0_COORDINATOR_URL", state.coordinator_url.trim_end_matches('/')) };
    let request = latent0_engine::daemon::ClientRequest {
        model: None,
        auth_token: None,
        prompt: prompt.to_owned(),
        max_new_tokens: max_tokens,
        shares,
        threshold: Some(threshold),
        worker_endpoints: selected_workers.iter().map(endpoint).collect(),
        replacement_endpoints: replacement_workers.iter().map(endpoint).collect(),
        relay_tickets: None,
        direct_endpoints: None,
        stop_at_eos: true,
        cache_scope: None,
        public_prefix: None,
        spare_on_demand: false,
        pieces: 1,
        piece_plan: None,
        cold_workers: 0,
        model_bytes: 0,
        slices: 1,
        image: None,
        image_b64: None,
        vlm_messages: None,
        json_schema: None,
        no_draft: false,
        security_mode: None,
    };
    let value = latent0_engine::daemon::run(&public, &request, None, &mut |_| Ok(()))?;
    let generated = value["generated"]
        .as_str()
        .map(str::to_owned)
        .context("inference result omitted generated text")?;
    Ok(LocalCompletion {
        generated,
        prompt_tokens: value["stats"]["prompt_tokens"].as_u64().unwrap_or(0),
        completion_tokens: value["stats"]["generated_tokens"].as_u64().unwrap_or(max_tokens as u64),
        prefill_wall_s: value["stats"]["prefill_wall_s"].as_f64().unwrap_or(0.0),
        per_generated_token_wall_s: value["stats"]["per_generated_token_wall_s"]
            .as_array()
            .map(|values| values.iter().filter_map(serde_json::Value::as_f64).collect())
            .unwrap_or_default(),
        round_trips: value["stats"]["round_trips"].as_u64().unwrap_or(0),
        bytes_up: value["stats"]["bytes_up"].as_u64().unwrap_or(0),
        bytes_down: value["stats"]["bytes_down"].as_u64().unwrap_or(0),
    })
}

/// One prepared verified client per model per process (kernel verified once).
fn prepared_client(model: &str) -> Result<std::sync::Arc<latent0::model::PublicModel>> {
    static CLIENTS: std::sync::Mutex<Vec<(String, std::sync::Arc<latent0::model::PublicModel>)>> = std::sync::Mutex::new(Vec::new());
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, c)) = clients.iter().find(|(m, _)| m == model) {
        return Ok(c.clone());
    }
    let c = std::sync::Arc::new(latent0_engine::daemon::prepare_client(model)?);
    clients.push((model.to_owned(), c.clone()));
    Ok(c)
}

fn submit_private_prompt(prompt: &str, max_tokens: usize) -> Result<()> {
    use std::time::Instant;

    ensure!((1..=128).contains(&max_tokens), "max-tokens must be 1..=128");
    let total_started = Instant::now();
    let profile = load_account()?;
    let api_token = profile
        .api_tokens
        .first()
        .context("no API token saved; run `latent0 auth new-api-token LABEL`")?;
    let worker_config_path = default_config_path();
    let default_coordinator_url = if worker_config_path.exists() {
        load_config(&worker_config_path)?.api_url
    } else {
        WorkerConfig::default().api_url
    };
    let coordinator_url = std::env::var("LATENT0_COORDINATOR_URL")
        .unwrap_or(default_coordinator_url);
    let state = LocalApiState {
        profile: profile.clone(),
        coordinator_url,
    };
    let task_id = uuid::Uuid::new_v4().to_string();
    let api_root = profile.api_url.trim_end_matches('/');
    let formatted_prompt = Zeroizing::new(format!("user: {prompt}\n"));
    let request_bytes = Zeroizing::new(serde_json::to_vec(&PrivatePrompt {
        model: "HuggingFaceTB/SmolLM2-135M-Instruct",
        prompt: formatted_prompt.as_str(),
        max_tokens,
    })?);
    let request_envelope = seal_private_bytes(
        &profile,
        &task_id,
        "request",
        &request_bytes,
    )?;

    let create_started = Instant::now();
    let created: serde_json::Value = api_request(
        api_token,
        "post",
        &format!("{api_root}/v1/tasks"),
        Some(serde_json::json!({
            "id":task_id,
            "kind":"e2ee.chat.completion",
            "payload":request_envelope
        })),
    )?;
    ensure!(created["id"].as_str() == Some(task_id.as_str()), "API returned a different task id");
    let create_ms = create_started.elapsed().as_millis();

    let claim_started = Instant::now();
    let claim: ClaimedPrivateTask = api_request(
        api_token,
        "post",
        &format!("{api_root}/v1/tasks/{task_id}/claim"),
        Some(serde_json::json!({})),
    )?;
    ensure!(claim.task_id == task_id, "API leased a different task");
    ensure!(claim.workers.len() >= 2, "API leased fewer than two workers");
    let claim_ms = claim_started.elapsed().as_millis();

    let inference_started = Instant::now();
    let inference = match local_generate(
        &state,
        &formatted_prompt,
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        max_tokens,
        Some(claim.workers),
    ) {
        Ok(result) => result,
        Err(error) => {
            let _ = api_post_no_response(
                api_token,
                &format!("{api_root}/v1/tasks/{task_id}/release"),
                None,
            );
            return Err(error).context("run private verified inference");
        }
    };
    let inference_ms = inference_started.elapsed().as_millis();

    let result_value = serde_json::json!({
        "generated":inference.generated.clone(),
        "usage":{
            "prompt_tokens":inference.prompt_tokens,
            "completion_tokens":inference.completion_tokens,
            "total_tokens":inference.prompt_tokens+inference.completion_tokens
        }
    });
    let result_envelope = seal_private_value(&profile, &task_id, "result", &result_value)?;
    let result_started = Instant::now();
    api_post_no_response(
        api_token,
        &format!("{api_root}/v1/tasks/{task_id}/result"),
        Some(result_envelope),
    )?;
    let result_upload_ms = result_started.elapsed().as_millis();

    let stored_task: serde_json::Value = api_request(
        api_token,
        "get",
        &format!("{api_root}/v1/tasks/{task_id}"),
        None,
    )?;
    ensure!(stored_task["status"] == "completed", "API did not mark the task completed");
    let decrypted_result = open_private_value(&profile, &task_id, "result", &stored_task["result"])?;
    ensure!(
        decrypted_result["generated"].as_str() == Some(inference.generated.as_str()),
        "stored encrypted result did not match the local inference result"
    );
    let total_ms = total_started.elapsed().as_millis();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id":task_id,
            "status":"completed",
            "generated":inference.generated,
            "verified":true,
            "usage":result_value["usage"],
            "timings_ms":{
                "api_create":create_ms,
                "api_claim":claim_ms,
                "verified_inference":inference_ms,
                "api_result_upload":result_upload_ms,
                "total":total_ms
            },
            "inference_metrics":{
                "prefill_wall_s":inference.prefill_wall_s,
                "per_generated_token_wall_s":inference.per_generated_token_wall_s,
                "round_trips":inference.round_trips,
                "bytes_up":inference.bytes_up,
                "bytes_down":inference.bytes_down
            },
            "privacy":"request and result encrypted with a CLI-held key; API stores ciphertext"
        }))?
    );
    Ok(())
}

fn seal_private_value(
    profile: &AccountProfile,
    task_id: &str,
    direction: &str,
    value: &serde_json::Value,
) -> Result<serde_json::Value> {
    let plaintext = Zeroizing::new(serde_json::to_vec(value)?);
    seal_private_bytes(profile, task_id, direction, &plaintext)
}

fn seal_private_bytes(
    profile: &AccountProfile,
    task_id: &str,
    direction: &str,
    plaintext: &[u8],
) -> Result<serde_json::Value> {
    let mut key = decode_hex(&profile.client_key)?;
    ensure!(key.len() == 32, "local client encryption key must be 32 bytes");
    let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|_| anyhow::anyhow!("invalid client key"))?;
    key.zeroize();
    let mut nonce = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce);
    let aad = format!("latent0-e2ee-task-v1:{}:{task_id}:{direction}", profile.user_id);
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: plaintext,
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| anyhow::anyhow!("encrypt private task data"))?;
    Ok(serde_json::json!({
        "version":1,
        "algorithm":"ChaCha20Poly1305",
        "nonce":hex(&nonce),
        "ciphertext":hex(&ciphertext)
    }))
}

fn open_private_value(
    profile: &AccountProfile,
    task_id: &str,
    direction: &str,
    envelope: &serde_json::Value,
) -> Result<serde_json::Value> {
    let mut key = decode_hex(&profile.client_key)?;
    ensure!(key.len() == 32, "local client encryption key must be 32 bytes");
    let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|_| anyhow::anyhow!("invalid client key"))?;
    key.zeroize();
    let nonce = decode_hex(envelope["nonce"].as_str().context("encrypted envelope has no nonce")?)?;
    let ciphertext = decode_hex(
        envelope["ciphertext"]
            .as_str()
            .context("encrypted envelope has no ciphertext")?,
    )?;
    ensure!(nonce.len() == 12, "invalid encrypted envelope nonce");
    let aad = format!("latent0-e2ee-task-v1:{}:{task_id}:{direction}", profile.user_id);
    let plaintext = cipher
        .decrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &ciphertext,
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| anyhow::anyhow!("encrypted task authentication failed"))?;
    let plaintext = Zeroizing::new(plaintext);
    Ok(serde_json::from_slice(&plaintext)?)
}

fn decode_hex(value: &str) -> Result<Vec<u8>> {
    ensure!(value.len().is_multiple_of(2), "invalid hex data");
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let digit = std::str::from_utf8(pair)?;
            Ok(u8::from_str_radix(digit, 16)?)
        })
        .collect()
}

fn api_post_no_response(
    token: &str,
    url: &str,
    body: Option<serde_json::Value>,
) -> Result<()> {
    let agent = ureq::AgentBuilder::new().build();
    let request = agent
        .post(url)
        .set("Authorization", &format!("Bearer {token}"));
    let response = match body {
        Some(body) => request.send_json(body),
        None => request.call(),
    }
    .with_context(|| format!("account API request POST {url}"))?;
    ensure!(response.status() < 300, "account API request did not succeed");
    Ok(())
}

fn valid_local_api_key(state: &LocalApiState, headers: &HttpHeaders) -> bool {
    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    provided.is_some_and(|provided| {
        state
            .profile
            .api_tokens
            .iter()
            .any(|token| constant_time_eq(token.as_bytes(), provided.as_bytes()))
    })
}

fn openai_error(status: HttpStatus, message: &str) -> Response {
    (
        status,
        HttpJson(serde_json::json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    for index in 0..left.len().max(right.len()) {
        difference |= usize::from(
            left.get(index).copied().unwrap_or(0) ^ right.get(index).copied().unwrap_or(0),
        );
    }
    difference == 0
}

#[derive(Clone, Debug, Args)]
pub struct InitArgs {
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub force: bool,
}

#[derive(Clone, Debug, Args)]
pub struct ConfigArgs {
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub coordinator_url: Option<String>,
    #[arg(long)]
    pub bind: Option<String>,
    #[arg(long)]
    pub endpoint_url: Option<String>,
    /// Use the coordinator's outbound WebSocket relay (default: true).
    #[arg(long)]
    pub relay_mode: Option<bool>,
    #[arg(long)]
    pub coordinator_public_key: Option<String>,
    #[arg(long)]
    pub max_load_percent: Option<u8>,
    #[arg(long)]
    pub max_threads: Option<u32>,
    /// Concurrent independent sessions (jobs) this worker serves, 1..=16. Each session runs on
    /// its own isolated party host; RAM and threads are split evenly between sessions.
    #[arg(long)]
    pub max_sessions: Option<u32>,
    /// Operator (trust domain) label: the scheduler never puts two workers with the same
    /// label into one quorum. Default: none (each worker is its own domain).
    #[arg(long)]
    pub operator: Option<String>,
    #[arg(long)]
    pub memory_mib: Option<u64>,
    #[arg(long)]
    pub cache_mib: Option<u64>,
    /// Run the exact share kernel on a GPU (Vulkan/Metal/DX12): an adapter name substring
    /// (e.g. `intel`) or `auto`; empty string = CPU only. Results stay bit-identical and are
    /// still Freivalds-checked by the client.
    #[arg(long)]
    pub gpu: Option<String>,
    /// Shard store shared with other workers on this machine (memory-mapped read-only, so
    /// co-located workers hold one copy of the public weights). Empty string = per-worker.
    /// Single-operator only: every process that can write the store (same Unix user) can
    /// alter weights another worker already verified and mapped. That cannot get a wrong
    /// result accepted (the client Freivalds-checks every output), but it can get an honest
    /// worker rejected. Never share a store between operators.
    #[arg(long)]
    pub shared_cache_dir: Option<String>,
    /// Weekly window, for example `Mon-Fri 18:00-23:00`; repeat to add windows.
    #[arg(long = "schedule", value_delimiter = ';')]
    pub schedules: Vec<String>,
    #[arg(long)]
    pub clear_schedule: bool,
    #[arg(long)]
    pub smart_mode: Option<bool>,
    #[arg(long)]
    pub paused: Option<bool>,
}

#[derive(Clone, Debug, Args)]
pub struct ConfigPathArgs {
    #[arg(long)]
    pub config: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[serde(deny_unknown_fields)]
pub struct WorkerConfig {
    pub api_url: String,
    pub worker_id: String,
    pub identity_path: PathBuf,
    pub bind: String,
    pub endpoint_url: String,
    pub relay_mode: bool,
    pub coordinator_public_key: Option<String>,
    pub max_load_percent: u8,
    pub max_threads: u32,
    pub max_sessions: u32,
    pub operator: Option<String>,
    pub max_memory_bytes: u64,
    pub max_cache_bytes: u64,
    pub gpu: Option<String>,
    pub shared_cache_dir: Option<PathBuf>,
    pub schedule: Vec<ScheduleWindow>,
    pub smart_mode: bool,
    pub paused: bool,
}

impl WorkerConfig {
    /// Capabilities advertised to the coordinator and the account API. `verified-id:<id>` binds
    /// the worker's Ed25519 verification identity (the one in its signed HELLO and receipts) to
    /// this account worker record, so the API can map verified readiness records back to it.
    pub fn capabilities(&self) -> Vec<String> {
        let mut c = vec![
            "secret-sharing".to_string(),
            "verified-shards".into(),
            format!("sessions:{}", self.max_sessions.clamp(1, 16)),
        ];
        c.extend(latent0_engine::node::hardware_capabilities());
        c.extend(latent0_sdk::version_capabilities());
        c.push(format!("disk:{}", self.max_cache_bytes));
        if let Some(op) = self.operator.as_ref().filter(|o| !o.is_empty()) {
            c.push(format!("operator:{op}"));
        }
        c.push("quant:q4_g32".into());
        let gpu_on = self.gpu.as_ref().is_some_and(|g| !g.is_empty());
        if gpu_on {
            c.push("accel:gpu".into());
        }
        let (gpus, vram, unified) =
            latent0_sdk::contributor::detect_gpu_inventory(gpu_on, self.max_memory_bytes);
        if gpus > 0 {
            c.push(format!("gpus:{gpus}"));
        }
        if vram > 0 {
            c.push(format!("vram:{vram}"));
        }
        if unified {
            c.push("gpu_unified:1".into());
        }
        // per-session memory budget: the scheduler fits model pieces to it (self-reported,
        // used for placement only; the worker's own LRU budget enforces it)
        c.push(format!("mem:{}", self.max_memory_bytes / self.max_sessions.clamp(1, 16) as u64));
        // permitted CPU threads (network capacity totals; advertised, not benchmark-verified)
        c.push(format!("threads:{}", self.max_threads.max(1)));
        if !self.worker_id.is_empty() {
            let dir = config_dir().join("workers").join(&self.worker_id);
            if std::fs::create_dir_all(&dir).is_ok() {
                if let Ok(id) = latent0_verify::load_or_create_identity(&dir) {
                    c.push(format!("verified-id:{}", id.id));
                }
            }
        }
        c
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScheduleWindow {
    pub days: Vec<String>,
    pub start: String,
    pub end: String,
}

#[derive(Debug, Deserialize)]
struct WorkerRecord {
    registration: serde_json::Value,
    heartbeat: serde_json::Value,
    relay_connected: bool,
    last_seen_unix_ms: u128,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        let dir = config_dir();
        Self {
            api_url: "http://127.0.0.1:8787".into(),
            worker_id: String::new(),
            identity_path: dir.join("worker.identity"),
            bind: "127.0.0.1:8745".into(),
            endpoint_url: "ws://127.0.0.1:8745/worker".into(),
            relay_mode: true,
            coordinator_public_key: None,
            // Keep a contributor to one Rayon thread and schedule it only when
            // the host has substantial CPU and memory headroom.
            max_load_percent: 35,
            max_threads: 1,
            max_sessions: 1,
            operator: None,
            max_memory_bytes: 2 * 1024 * 1024 * 1024,
            max_cache_bytes: 2 * 1024 * 1024 * 1024,
            gpu: Some("auto".into()),
            shared_cache_dir: None,
            schedule: Vec::new(),
            smart_mode: true,
            paused: false,
        }
    }
}

pub fn run(command: WorkerCommand) -> Result<()> {
    match command {
        WorkerCommand::Init(args) => init(args),
        WorkerCommand::Config(args) => configure(args),
        WorkerCommand::Register(args) => register(args),
        WorkerCommand::Status(args) => status(args),
        WorkerCommand::List(args) => list_workers(args),
        WorkerCommand::Run(args) => run_worker(args),
    }
}

fn init(args: InitArgs) -> Result<()> {
    let path = args.config.unwrap_or_else(default_config_path);
    ensure!(
        args.force || !path.exists(),
        "config {} already exists (use --force)",
        path.display()
    );
    if args.force && path.exists() {
        std::fs::remove_file(&path)?;
    }
    let mut config = WorkerConfig::default();
    config.identity_path = path
        .parent()
        .unwrap_or(Path::new("."))
        .join("worker.identity");
    let identity = NoiseIdentity::generate().map_err(|error| anyhow::anyhow!(error.to_string()))?;
    if config.identity_path.exists() {
        ensure!(
            args.force,
            "worker identity {} already exists",
            config.identity_path.display()
        );
        std::fs::remove_file(&config.identity_path)?;
    }
    identity
        .save_to(&config.identity_path)
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    config.worker_id = format!("worker-{}", hex(&identity.public[..6]));
    config.endpoint_url = session_endpoint(&config.api_url, &config.worker_id)?;
    save_config(&path, &config)?;
    println!("Created worker config: {}", path.display());
    println!("Worker id: {}", config.worker_id);
    println!("Public identity: {}", hex(&identity.public));
    println!("Private identity: {}", config.identity_path.display());
    Ok(())
}

fn configure(args: ConfigArgs) -> Result<()> {
    let path = args.config.unwrap_or_else(default_config_path);
    let mut config = load_config(&path)?;
    let mut changed = false;
    if let Some(url) = args.coordinator_url {
        validate_coordinator_url(&url)?;
        config.api_url = url.trim_end_matches('/').to_owned();
        if config.relay_mode {
            config.endpoint_url = session_endpoint(&config.api_url, &config.worker_id)?;
        }
        changed = true;
    }
    if let Some(bind) = args.bind {
        config.bind = bind;
        if !config.relay_mode {
            config.endpoint_url = format!("ws://{}/{}", config.bind, config.worker_id);
        }
        changed = true;
    }
    if let Some(endpoint) = args.endpoint_url {
        ensure!(
            endpoint.starts_with("ws://") || endpoint.starts_with("wss://"),
            "worker endpoint URL must use ws:// or wss://"
        );
        config.endpoint_url = endpoint;
        changed = true;
    }
    if let Some(relay_mode) = args.relay_mode {
        config.relay_mode = relay_mode;
        if relay_mode {
            config.endpoint_url = session_endpoint(&config.api_url, &config.worker_id)?;
        } else {
            config.endpoint_url = format!("ws://{}/{}", config.bind, config.worker_id);
        }
        changed = true;
    }
    if let Some(key) = args.coordinator_public_key {
        ensure!(
            key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "coordinator public key must be 32-byte hex"
        );
        config.coordinator_public_key = Some(key.to_lowercase());
        changed = true;
    }
    if let Some(load) = args.max_load_percent {
        ensure!(load <= 100, "max-load-percent must be between 0 and 100");
        config.max_load_percent = load;
        changed = true;
    }
    if let Some(threads) = args.max_threads {
        ensure!(threads > 0, "max-threads must be positive");
        config.max_threads = threads;
        changed = true;
    }
    if let Some(sessions) = args.max_sessions {
        ensure!((1..=16).contains(&sessions), "max-sessions must be 1..=16");
        config.max_sessions = sessions;
        changed = true;
    }
    ensure!(
        config.max_sessions.max(1) <= config.max_threads.max(1),
        "each concurrent session needs at least one thread: max-sessions ({}) exceeds max-threads ({})",
        config.max_sessions,
        config.max_threads
    );
    if let Some(gpu) = args.gpu {
        ensure!(gpu.len() <= 64 && gpu.chars().all(|c| c.is_ascii_alphanumeric() || " ._-()".contains(c)), "gpu: an adapter name substring or auto");
        config.gpu = (!gpu.is_empty()).then_some(gpu);
        changed = true;
    }
    if let Some(dir) = args.shared_cache_dir {
        config.shared_cache_dir = (!dir.is_empty()).then(|| PathBuf::from(dir));
        changed = true;
    }
    if let Some(op) = args.operator {
        ensure!(op.is_empty() || valid_operator_label(&op), "operator label: up to 64 of [A-Za-z0-9._-]");
        config.operator = (!op.is_empty()).then_some(op);
        changed = true;
    }
    if let Some(mib) = args.memory_mib {
        ensure!(mib > 0, "memory-mib must be positive");
        config.max_memory_bytes = mib
            .checked_mul(1024 * 1024)
            .context("memory limit overflow")?;
        changed = true;
    }
    if let Some(mib) = args.cache_mib {
        ensure!(mib > 0, "cache-mib must be positive");
        config.max_cache_bytes = mib
            .checked_mul(1024 * 1024)
            .context("cache limit overflow")?;
        changed = true;
    }
    if args.clear_schedule {
        config.schedule.clear();
        changed = true;
    }
    for schedule in args.schedules {
        config.schedule.push(parse_schedule(&schedule)?);
        changed = true;
    }
    if let Some(smart) = args.smart_mode {
        config.smart_mode = smart;
        changed = true;
    }
    if let Some(paused) = args.paused {
        config.paused = paused;
        changed = true;
    }
    validate_config(&config)?;
    if changed {
        save_config(&path, &config)?;
    }
    println!("{}", toml::to_string_pretty(&config)?);
    Ok(())
}

fn register(args: ConfigPathArgs) -> Result<()> {
    let config = load_config(args.config.as_deref().unwrap_or(&default_config_path()))?;
    validate_config(&config)?;
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN")
        .context("set LATENT0_COORDINATOR_TOKEN to register with the coordinator")?;
    let identity = NoiseIdentity::load_from(&config.identity_path)
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    let body = serde_json::json!({
        "worker_id": config.worker_id,
        "public_key": hex(&identity.public),
        "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        "capabilities": config.capabilities(),
        "max_threads": config.max_threads,
        "max_memory_bytes": config.max_memory_bytes,
        "max_cache_bytes": config.max_cache_bytes,
        "schedule": config.schedule,
        "smart_mode": config.smart_mode,
        "endpoint_url": config.endpoint_url,
    });
    let response: serde_json::Value = api_request(
        &token,
        "post",
        &format!("{}/v1/workers/register", config.api_url),
        Some(body),
    )?;
    println!(
        "Registered {} with coordinator at {}",
        config.worker_id, config.api_url
    );
    println!("{}", serde_json::to_string_pretty(&response)?);
    if account_path().exists() {
        register_account_worker(&config, &identity)?;
    }
    Ok(())
}

fn register_account_worker(config: &WorkerConfig, identity: &NoiseIdentity) -> Result<()> {
    let profile = load_account()?;
    let token = profile.contributor_tokens.first().context(
        "no contributor token is linked; run `latent0 auth new-contributor-token` or `latent0 auth link-contributor TOKEN`",
    )?;
    let body = serde_json::json!({
        "worker_id": config.worker_id,
        "public_key": hex(&identity.public),
        "endpoint_url": config.endpoint_url,
        "capabilities": config.capabilities(),
    });
    let registered: serde_json::Value = api_request(
        token,
        "post",
        &format!(
            "{}/v1/workers/register",
            profile.api_url.trim_end_matches('/')
        ),
        Some(body),
    )?;
    println!(
        "Linked worker {} to account {}: {}",
        config.worker_id, profile.user_id, registered["state"]
    );
    Ok(())
}

fn status(args: ConfigPathArgs) -> Result<()> {
    let config = load_config(args.config.as_deref().unwrap_or(&default_config_path()))?;
    println!("Worker {}", config.worker_id);
    println!(
        "Policy: {} threads, {} MiB RAM, {} MiB cache; smart={}, paused={}",
        config.max_threads,
        config.max_memory_bytes / 1048576,
        config.max_cache_bytes / 1048576,
        config.smart_mode,
        config.paused
    );
    println!(
        "Schedule: {}",
        if config.schedule.is_empty() {
            "always".into()
        } else {
            config
                .schedule
                .iter()
                .map(format_window)
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    if let Ok(token) = std::env::var("LATENT0_COORDINATOR_TOKEN") {
        let url = format!("{}/v1/workers/{}", config.api_url, config.worker_id);
        let record: WorkerRecord = api_request(&token, "get", &url, None)?;
        println!("Coordinator: {}", config.api_url);
        println!("Last heartbeat (unix ms): {}", record.last_seen_unix_ms);
        println!(
            "Registration: {}",
            serde_json::to_string_pretty(&record.registration)?
        );
        println!("Live state: {}", record.heartbeat);
        println!("Coordinator relay connected: {}", record.relay_connected);
    } else {
        println!("Coordinator status unavailable; set LATENT0_COORDINATOR_TOKEN.");
    }
    Ok(())
}

fn list_workers(args: ConfigPathArgs) -> Result<()> {
    let config = load_config(args.config.as_deref().unwrap_or(&default_config_path()))?;
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN")
        .context("set LATENT0_COORDINATOR_TOKEN to list workers")?;
    let records: Vec<WorkerRecord> = api_request(
        &token,
        "get",
        &format!("{}/v1/workers", config.api_url),
        None,
    )?;
    if records.is_empty() {
        println!("No workers are registered at {}", config.api_url);
        return Ok(());
    }
    for record in records {
        let registration = &record.registration;
        println!(
            "{} | relay={} | state={} | endpoint={} | key={}",
            registration["worker_id"].as_str().unwrap_or("?"),
            record.relay_connected,
            record.heartbeat["state"].as_str().unwrap_or("?"),
            registration["endpoint_url"].as_str().unwrap_or("?"),
            registration["public_key"].as_str().unwrap_or("?")
        );
    }
    Ok(())
}

fn run_worker(args: ConfigPathArgs) -> Result<()> {
    let path = args.config.unwrap_or_else(default_config_path);
    let mut config = load_config(&path)?;
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN")
        .context("set LATENT0_COORDINATOR_TOKEN before running a worker")?;
    let _coordinator_key = config.coordinator_public_key.as_deref()
        .context("set coordinator-public-key with `latent0 worker config`; verified mode requires a pinned registry key")?;
    let _identity = NoiseIdentity::load_from(&config.identity_path)
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    register(ConfigPathArgs {
        config: Some(path.clone()),
    })?;
    let (event_sender, event_receiver) = std::sync::mpsc::channel();
    let account_profile = if account_path().exists() {
        Some(load_account()?)
    } else {
        None
    };
    let account_events = if let Some(account) = &account_profile {
        let token = account
            .contributor_tokens
            .first()
            .context("account has no linked contributor token")?
            .clone();
        let api_url = account.api_url.clone();
        let worker_id = config.worker_id.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            worker_event_loop(api_url, worker_id, token, thread_stop, event_sender)
        });
        Some(stop)
    } else {
        None
    };
    let workers_dir = config_dir().join("workers").join(&config.worker_id);
    let running = Arc::new(AtomicBool::new(true));
    let signal = Arc::clone(&running);
    ctrlc::set_handler(move || signal.store(false, Ordering::SeqCst))
        .context("install Ctrl-C handler")?;
    // in-process party host: relay slots run on threads of this process (no worker service)
    let mut host: Option<InProcessHost> = None;
    let mut last_heartbeat = Instant::now() - Duration::from_secs(10);
    let mut remotely_paused = false;
    eprintln!("Worker {} starting; Ctrl-C stops it", config.worker_id);
    while running.load(Ordering::SeqCst) {
        while let Ok(event) = event_receiver.try_recv() {
            match event["type"].as_str() {
                Some("command") => match event["command"]["action"].as_str() {
                    Some("pause") => {
                        remotely_paused = true;
                        eprintln!("worker paused by API command");
                    }
                    Some("resume") => {
                        remotely_paused = false;
                        eprintln!("worker resumed by API command");
                    }
                    Some("shutdown") => {
                        running.store(false, Ordering::SeqCst);
                    }
                    Some("restart") => {
                        eprintln!("worker restart requested by API command; reloading config and restarting engine");
                        if let Ok(reloaded) = load_config(&path) {
                            config = reloaded;
                        }
                        if let Some(h) = host.as_ref() { h.pause(); }
                    }
                    // S8: the coordinator asks this worker to load a piece ahead of demand (verified
                    // like a real job; runs in the background on an idle host, never blocks sessions)
                    Some("prefetch") => match host.as_ref() {
                        Some(h) if h.is_paused() => eprintln!("prefetch skipped: the worker is paused"),
                        Some(h) => {
                            let pool = h.pool.clone();
                            let job = event["command"]["job"].to_string();
                            let manifest = event["command"]["manifest"].to_string();
                            std::thread::spawn(move || match pool.prefetch(job.as_bytes(), manifest.as_bytes()) {
                                Ok(info) => eprintln!(
                                    "prefetched piece {:?} of {} ({} shards, {:.1} MB, {} downloaded) in {:.1}s",
                                    info.piece,
                                    info.model_digest,
                                    info.piece_shards,
                                    info.piece_bytes as f64 / 1e6,
                                    info.fetch.misses,
                                    info.job_s
                                ),
                                Err(e) => eprintln!("prefetch skipped: {e:#}"),
                            });
                        }
                        None => eprintln!("prefetch skipped: the worker is not running (schedule or smart mode)"),
                    },
                    Some("evict") => match host.as_ref() {
                        Some(h) => {
                            let pool = h.pool.clone();
                            let digest = event["command"]["model_digest"].as_str().map(str::to_owned);
                            if let Some(d) = digest {
                                std::thread::spawn(move || {
                                    let rep = pool.evict_model(&d);
                                    eprintln!(
                                        "evicted model {} ({} shards, {:.1} MB freed, reason={})",
                                        d,
                                        rep.shards_evicted,
                                        rep.bytes_freed as f64 / 1e6,
                                        rep.reason
                                    );
                                });
                            }
                        }
                        None => eprintln!("evict skipped: worker host not running"),
                    },
                    Some("invalidate") => match host.as_ref() {
                        Some(h) => {
                            let pool = h.pool.clone();
                            let obsolete = event["command"]["obsolete_model_digest"].as_str().map(str::to_owned);
                            let active = event["command"]["active_model_digest"].as_str().map(str::to_owned);
                            if let Some(obs) = obsolete {
                                std::thread::spawn(move || {
                                    let rep = pool.invalidate_model_version(&obs, active.as_deref());
                                    eprintln!(
                                        "invalidated obsolete model {} ({} shards, {:.1} MB freed)",
                                        obs,
                                        rep.shards_evicted,
                                        rep.bytes_freed as f64 / 1e6
                                    );
                                });
                            }
                        }
                        None => eprintln!("invalidate skipped: worker host not running"),
                    },
                    Some("status") => eprintln!(
                        "worker command status: {}",
                        if host.as_ref().is_some_and(|h| !h.is_paused()) { "active" } else { "paused" }
                    ),
                    Some(action) => eprintln!("ignored unsupported worker command {action:?}"),
                    None => eprintln!("ignored malformed API command"),
                },
                Some("task.offer") => eprintln!(
                    "received cloud task offer {}; the API orchestrates verified inference",
                    event["task_id"].as_str().unwrap_or("?")
                ),
                Some(event_type) => eprintln!("API worker event: {event_type}"),
                None => eprintln!("ignored malformed API event"),
            }
        }
        let scheduled = schedule_allows(&config, Local::now());
        let smart_idle = !config.smart_mode
            || system_has_capacity(config.max_load_percent, config.max_memory_bytes);
        let should_run = scheduled && smart_idle && !remotely_paused;
        if should_run && host.is_none() {
            host = Some(InProcessHost::start(&config, &workers_dir, &token)?);
            eprintln!("worker active at {} (in-process party host)", config.endpoint_url);
        } else if should_run && host.as_ref().is_some_and(|h| h.is_paused()) {
            host.as_ref().unwrap().resume();
            eprintln!("worker resumed");
        } else if !should_run && host.as_ref().is_some_and(|h| !h.is_paused()) {
            host.as_ref().unwrap().pause();
            eprintln!("worker paused by schedule or smart-mode load policy (a session in progress finishes)");
        }
        if last_heartbeat.elapsed() >= Duration::from_secs(5) {
            let state = if should_run { "available" } else { "paused" };
            send_heartbeat(&token, &config, state)?;
            if let Some(account) = &account_profile {
                let contributor = account
                    .contributor_tokens
                    .first()
                    .context("account has no contributor token")?;
                if let Err(error) =
                    send_account_heartbeat(account, contributor, &config.worker_id, state)
                {
                    eprintln!("account API heartbeat failed; retrying next interval: {error:#}");
                }
                if let Some(h) = host.as_ref() {
                    h.report_usage(account, contributor, &config.worker_id);
                }
            }
            last_heartbeat = Instant::now();
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    if let Some(h) = host.as_ref() {
        h.pause();
        if let Some(account) = &account_profile {
            if let Some(contributor) = account.contributor_tokens.first() {
                h.report_usage(account, contributor, &config.worker_id);
            }
        }
    }
    if let Some(stop) = account_events {
        stop.store(true, Ordering::SeqCst);
    }
    send_heartbeat(&token, &config, "paused")?;
    if let Some(account) = &account_profile {
        if let Some(contributor) = account.contributor_tokens.first() {
            send_account_heartbeat(account, contributor, &config.worker_id, "offline")?;
        }
    }
    Ok(())
}

fn send_account_heartbeat(
    account: &AccountProfile,
    token: &str,
    worker_id: &str,
    state: &str,
) -> Result<()> {
    ureq::AgentBuilder::new()
        .build()
        .post(&format!(
            "{}/v1/workers/{worker_id}/heartbeat",
            account.api_url.trim_end_matches('/')
        ))
        .set("Authorization", &format!("Bearer {token}"))
        .send_json(serde_json::json!({"state":state}))
        .context("send account API worker heartbeat")?;
    Ok(())
}

fn worker_event_loop(
    api_url: String,
    worker_id: String,
    token: String,
    stop: Arc<AtomicBool>,
    events: std::sync::mpsc::Sender<serde_json::Value>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("cannot start API event runtime: {error}");
            return;
        }
    };
    runtime.block_on(async move {
        let ws_origin = api_url.strip_prefix("https://").map(|rest| format!("wss://{rest}"))
            .or_else(|| api_url.strip_prefix("http://").map(|rest| format!("ws://{rest}")));
        let Some(ws_origin) = ws_origin else { eprintln!("invalid account API URL for worker events"); return; };
        let endpoint = format!("{}/v1/workers/{worker_id}/events", ws_origin.trim_end_matches('/'));
        while !stop.load(Ordering::SeqCst) {
            let connection = async {
                let mut request = endpoint.as_str().into_client_request()?;
                request.headers_mut().insert("authorization", format!("Bearer {token}").parse()?);
                let (mut socket, _) = tokio_tungstenite::connect_async(request).await?;
                eprintln!("connected to account API worker event stream");
                while !stop.load(Ordering::SeqCst) {
                    tokio::select! {
                        incoming = socket.next() => match incoming {
                            Some(Ok(tokio_tungstenite::tungstenite::Message::Text(text))) => {
                                if let Ok(value) = serde_json::from_str(text.as_ref()) { let _ = events.send(value); }
                            },
                            Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) | None | Some(Err(_)) => break,
                            _ => {},
                        },
                        _ = tokio::time::sleep(Duration::from_millis(250)) => {},
                    }
                }
                Ok::<(), anyhow::Error>(())
            }.await;
            if let Err(error) = connection { eprintln!("account API event stream ended: {error}"); }
            if !stop.load(Ordering::SeqCst) { tokio::time::sleep(Duration::from_secs(2)).await; }
        }
    });
}

/// The contributor's party host, in this process: one relay thread per session slot keeps an
/// idle relay at the coordinator and serves one verified session at a time.
struct InProcessHost {
    paused: Arc<AtomicBool>,
    pool: Arc<latent0_engine::node::PartyPool>,
}

impl InProcessHost {
    fn start(config: &WorkerConfig, workers: &Path, token: &str) -> Result<Self> {
        let pool = Arc::new(latent0_engine::node::PartyPool::new(latent0_engine::node::NodeConfig {
            identity_file: config.identity_path.clone(),
            party_id: 0,
            threads: (config.max_threads / config.max_sessions.max(1)).max(1) as usize,
            verified_worker_dir: Some(workers.to_path_buf()),
            coordinator_public_key: config.coordinator_public_key.clone(),
            // the exposure ledger's trust domain (namespaced label, else this worker)
            operator: Some(ledger_operator(config)),
            // each concurrent session gets an equal share of the RAM budget
            memory_limit_bytes: Some(config.max_memory_bytes / config.max_sessions.max(1) as u64),
            cache_limit_bytes: Some(config.max_cache_bytes),
            gpu: config.gpu.clone().filter(|g| !g.is_empty()),
            shared_cache_dir: config.shared_cache_dir.clone(),
            malicious: None,
        })?);
        if let Err(error) = pool.prewarm() {
            eprintln!("worker host prewarm failed: {error:#}");
        }
        let paused = Arc::new(AtomicBool::new(false));
        ensure!(config.relay_mode, "direct (non-relay) workers are not supported by `worker run`; use relay mode");
        for _ in 0..config.max_sessions.max(1) {
            let (pool, paused, endpoint, token) = (pool.clone(), paused.clone(), config.endpoint_url.clone(), token.to_owned());
            std::thread::spawn(move || {
                let mut backoff = Duration::from_millis(100);
                loop {
                    if paused.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(250));
                        continue;
                    }
                    let started = Instant::now();
                    match latent0_engine::node::serve_relay_connection(&endpoint, &token, &pool) {
                        Ok(()) => backoff = Duration::from_millis(100),
                        Err(error) => {
                            if started.elapsed() > Duration::from_secs(2) {
                                eprintln!("worker session ended with error: {error:#}");
                            } else {
                                std::thread::sleep(backoff);
                                backoff = (backoff * 2).min(Duration::from_secs(2));
                            }
                        }
                    }
                }
            });
        }
        Ok(Self { paused, pool })
    }

    /// Attest finished sessions' signed receipts to the account API (settlement pays workers
    /// from these attestations). Unreported jobs stay queued for the next try.
    fn report_usage(&self, account: &AccountProfile, token: &str, worker_id: &str) {
        let served: Vec<(String, String, u64)> = std::mem::take(&mut *self.pool.stats.served.lock().unwrap_or_else(|e| e.into_inner()));
        if served.is_empty() {
            return;
        }
        let api = match latent0_sdk::Api::new(&account.api_url, token) {
            Ok(a) => a,
            Err(error) => return eprintln!("usage report: {error:#}"),
        };
        let mut failed = Vec::new();
        for (job, part, n) in served {
            if let Err(error) = api.report_usage(worker_id, &job, &part, n) {
                eprintln!("usage report for {job} failed; retrying: {error:#}");
                failed.push((job, part, n));
            }
        }
        self.pool.stats.served.lock().unwrap_or_else(|e| e.into_inner()).extend(failed);
    }

    fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
}

fn session_endpoint(api_url: &str, worker_id: &str) -> Result<String> {
    let (scheme, ws_scheme) = if let Some(rest) = api_url.strip_prefix("https://") {
        (rest, "wss://")
    } else if let Some(rest) = api_url.strip_prefix("http://") {
        (rest, "ws://")
    } else {
        bail!("coordinator URL must use http:// or https://")
    };
    ensure!(!worker_id.is_empty(), "worker id is empty");
    Ok(format!(
        "{ws_scheme}{scheme}/v1/workers/{worker_id}/session"
    ))
}

fn validate_coordinator_url(url: &str) -> Result<()> {
    ensure!(
        url.starts_with("http://") || url.starts_with("https://"),
        "service URL must use http:// or https://"
    );
    ensure!(
        !url.contains('?') && !url.contains('#'),
        "service URL must be an origin without query or fragment"
    );
    if let Some(authority) = url.strip_prefix("http://") {
        let authority = authority.split('/').next().unwrap_or_default();
        let host = if authority.starts_with('[') {
            authority.split(']').next().unwrap_or_default()
        } else {
            authority.split(':').next().unwrap_or_default()
        };
        ensure!(
            matches!(host, "127.0.0.1" | "localhost" | "[::1]"),
            "plain HTTP is allowed only for loopback; use HTTPS for a remote service"
        );
    }
    Ok(())
}

fn send_heartbeat(token: &str, config: &WorkerConfig, state: &str) -> Result<()> {
    let body = serde_json::json!({
        "state": state,
        "threads_in_use": 0,
        "memory_bytes": 0,
        "cache_bytes": 0,
    });
    let response = ureq::AgentBuilder::new()
        .build()
        .post(&format!(
            "{}/v1/workers/{}/heartbeat",
            config.api_url, config.worker_id
        ))
        .set("Authorization", &format!("Bearer {token}"))
        .send_json(body)
        .context("send worker heartbeat")?;
    ensure!(
        (200..300).contains(&response.status()),
        "coordinator rejected heartbeat with HTTP {}",
        response.status()
    );
    Ok(())
}

fn system_has_capacity(max_load_percent: u8, worker_memory_budget: u64) -> bool {
    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1) as f64;
    let available_bytes = {
        let b = latent0_verify::meminfo("MemAvailable:");
        (b > 0).then_some(b)
    };
    #[cfg(target_os = "linux")]
    let load = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|contents| contents.split_whitespace().next()?.parse::<f64>().ok());
    #[cfg(target_os = "macos")]
    let load = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .and_then(|o| o.status.success().then_some(o.stdout))
        .and_then(|b| String::from_utf8(b).ok())
        .and_then(|s| {
            s.trim()
                .trim_matches(|c| c == '{' || c == '}')
                .split_whitespace()
                .next()?
                .parse::<f64>()
                .ok()
        });
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let load: Option<f64> = None;

    resource_headroom_allows(
        max_load_percent,
        worker_memory_budget,
        load,
        cpus,
        available_bytes,
    )
}

fn resource_headroom_allows(
    max_load_percent: u8,
    worker_memory_budget: u64,
    load: Option<f64>,
    cpus: f64,
    available_bytes: Option<u64>,
) -> bool {
    let Some(load) = load else {
        return false;
    };
    let Some(floor) = worker_memory_budget.checked_add(1024 * 1024 * 1024) else {
        return false;
    };
    load.is_finite()
        && cpus.is_finite()
        && cpus > 0.0
        && load / cpus * 100.0 <= f64::from(max_load_percent)
        && available_bytes.is_some_and(|available| available >= floor)
}

fn api_request<T: for<'de> Deserialize<'de>>(
    token: &str,
    method: &str,
    url: &str,
    body: Option<serde_json::Value>,
) -> Result<T> {
    let agent = ureq::AgentBuilder::new().build();
    let request = match method {
        "post" => agent.post(url),
        "get" => agent.get(url),
        _ => bail!("unsupported API method"),
    }
    .set("Authorization", &format!("Bearer {token}"));
    let response = match body {
        Some(body) => request.send_json(body),
        None => request.call(),
    }
    .with_context(|| format!("coordinator API request {method} {url}"))?;
    Ok(response.into_json()?)
}

fn unauthed_post<T: for<'de> Deserialize<'de>>(url: &str, body: serde_json::Value) -> Result<T> {
    Ok(ureq::AgentBuilder::new()
        .build()
        .post(url)
        .send_json(body)
        .with_context(|| format!("account API request POST {url}"))?
        .into_json()?)
}

fn load_config(path: &Path) -> Result<WorkerConfig> {
    let contents =
        std::fs::read_to_string(path).with_context(|| format!("read config {}", path.display()))?;
    let config: WorkerConfig =
        toml::from_str(&contents).with_context(|| format!("parse config {}", path.display()))?;
    validate_config(&config)?;
    Ok(config)
}

fn save_config(path: &Path, config: &WorkerConfig) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let contents = toml::to_string_pretty(config)?;
    let temp = path.with_extension("toml.tmp");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp).or_else(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            std::fs::remove_file(&temp)?;
            options.open(&temp)
        } else {
            Err(error)
        }
    })?;
    use std::io::Write;
    file.write_all(contents.as_bytes())?;
    file.sync_all()?;
    std::fs::rename(temp, path)?;
    Ok(())
}

fn valid_operator_label(op: &str) -> bool {
    (1..=64).contains(&op.len()) && op.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

/// The exposure ledger's trust-domain string for this worker. Labels and the per-worker
/// default live in separate namespaces, so a chosen label can never equal another worker's
/// default domain (no cross-worker blocking by impersonating a label).
fn ledger_operator(config: &WorkerConfig) -> String {
    match config.operator.as_deref().filter(|o| !o.is_empty()) {
        Some(label) => format!("op:{label}"),
        None => format!("id:{}", config.worker_id),
    }
}

fn validate_config(config: &WorkerConfig) -> Result<()> {
    validate_coordinator_url(&config.api_url)?;
    ensure!(
        !config.worker_id.is_empty(),
        "worker id is empty; run `latent0 worker init`"
    );
    ensure!(
        config.max_threads > 0 && config.max_memory_bytes > 0 && config.max_cache_bytes > 0,
        "resource limits must be positive"
    );
    ensure!(
        config.max_load_percent <= 100,
        "max-load-percent must be between 0 and 100"
    );
    ensure!(
        (1..=16).contains(&config.max_sessions) && config.max_sessions <= config.max_threads,
        "max-sessions must be 1..=16 and at most max-threads (each session needs a thread)"
    );
    if let Some(op) = &config.operator {
        ensure!(valid_operator_label(op), "operator label: 1..=64 of [A-Za-z0-9._-]");
    }
    ensure!(
        !config.bind.is_empty()
            && (config.endpoint_url.starts_with("ws://")
                || config.endpoint_url.starts_with("wss://")),
        "invalid worker bind or endpoint URL"
    );
    for window in &config.schedule {
        validate_window(window)?;
    }
    Ok(())
}

fn validate_window(window: &ScheduleWindow) -> Result<()> {
    ensure!(!window.days.is_empty(), "schedule window has no weekdays");
    ensure!(
        window.days.iter().all(|day| parse_weekday(day).is_some()),
        "invalid weekday in schedule"
    );
    let start = NaiveTime::parse_from_str(&window.start, "%H:%M")
        .context("schedule start must be HH:MM")?;
    let end =
        NaiveTime::parse_from_str(&window.end, "%H:%M").context("schedule end must be HH:MM")?;
    ensure!(
        start < end,
        "schedule end must be later than start on the same day"
    );
    Ok(())
}

fn parse_schedule(value: &str) -> Result<ScheduleWindow> {
    let (days, hours) = value
        .split_once(' ')
        .context("schedule format is `Mon-Fri 09:00-17:00`")?;
    let (start, end) = hours
        .split_once('-')
        .context("schedule format is `Mon-Fri 09:00-17:00`")?;
    let days = parse_days(days)?;
    let window = ScheduleWindow {
        days,
        start: start.into(),
        end: end.into(),
    };
    validate_window(&window)?;
    Ok(window)
}

fn parse_days(value: &str) -> Result<Vec<String>> {
    let names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    let mut parts = value.split(',');
    let mut days = Vec::new();
    for part in parts.by_ref() {
        if let Some((start, end)) = part.split_once('-') {
            let a = names
                .iter()
                .position(|day| *day == start)
                .context("invalid schedule weekday")?;
            let b = names
                .iter()
                .position(|day| *day == end)
                .context("invalid schedule weekday")?;
            ensure!(a <= b, "schedule ranges cannot wrap across Sunday");
            days.extend(names[a..=b].iter().map(|day| (*day).to_owned()));
        } else {
            ensure!(names.contains(&part), "invalid schedule weekday `{part}`");
            days.push(part.to_owned());
        }
    }
    let mut unique = Vec::new();
    for day in days {
        if !unique.contains(&day) {
            unique.push(day);
        }
    }
    let days = unique;
    ensure!(!days.is_empty(), "schedule has no weekdays");
    Ok(days)
}

fn format_window(window: &ScheduleWindow) -> String {
    format!("{} {}-{}", window.days.join(","), window.start, window.end)
}

fn parse_weekday(value: &str) -> Option<Weekday> {
    match value {
        "Mon" => Some(Weekday::Mon),
        "Tue" => Some(Weekday::Tue),
        "Wed" => Some(Weekday::Wed),
        "Thu" => Some(Weekday::Thu),
        "Fri" => Some(Weekday::Fri),
        "Sat" => Some(Weekday::Sat),
        "Sun" => Some(Weekday::Sun),
        _ => None,
    }
}

pub fn schedule_allows(config: &WorkerConfig, now: chrono::DateTime<Local>) -> bool {
    if config.paused {
        return false;
    }
    if config.schedule.is_empty() {
        return true;
    }
    let day = match now.weekday() {
        Weekday::Mon => "Mon",
        Weekday::Tue => "Tue",
        Weekday::Wed => "Wed",
        Weekday::Thu => "Thu",
        Weekday::Fri => "Fri",
        Weekday::Sat => "Sat",
        Weekday::Sun => "Sun",
    };
    let time = now.time();
    config.schedule.iter().any(|window| {
        window.days.iter().any(|candidate| candidate == day)
            && NaiveTime::parse_from_str(&window.start, "%H:%M").is_ok_and(|start| time >= start)
            && NaiveTime::parse_from_str(&window.end, "%H:%M").is_ok_and(|end| time < end)
    })
}

fn config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("latent0")
}

fn default_config_path() -> PathBuf {
    config_dir().join("worker.toml")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn worker_heartbeat_accepts_coordinator_preload_response() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let config = WorkerConfig {
            api_url: format!("http://{}", listener.local_addr().unwrap()),
            worker_id: "worker-test".into(),
            ..WorkerConfig::default()
        };
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            reader.read_exact(&mut vec![0; length]).unwrap();
            let response = r#"{"residency_actions":[]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response.len(),
                response
            )
            .unwrap();
        });
        let result = send_heartbeat("test-token", &config, "available");
        server.join().unwrap();
        result.unwrap();
    }

    #[test]
    fn parses_weekday_ranges_and_schedule_windows() {
        let window = parse_schedule("Mon-Fri,Sun 08:30-17:00").unwrap();
        assert_eq!(window.days, vec!["Mon", "Tue", "Wed", "Thu", "Fri", "Sun"]);
        assert!(parse_schedule("Fri-Mon 08:00-10:00").is_err());
        assert!(parse_schedule("Mon 17:00-09:00").is_err());
    }

    #[test]
    fn relay_session_endpoint_follows_http_scheme_and_worker_identity() {
        assert_eq!(
            session_endpoint("http://coordinator.example:8787", "worker-a").unwrap(),
            "ws://coordinator.example:8787/v1/workers/worker-a/session"
        );
        assert_eq!(
            session_endpoint("https://coordinator.example", "worker-a").unwrap(),
            "wss://coordinator.example/v1/workers/worker-a/session"
        );
        assert!(session_endpoint("file:///tmp", "worker-a").is_err());
    }

    #[test]
    fn coordinator_url_requires_tls_off_loopback() {
        assert!(validate_coordinator_url("http://127.0.0.1:8787").is_ok());
        assert!(validate_coordinator_url("https://coordinator.example").is_ok());
        assert!(validate_coordinator_url("http://coordinator.example").is_err());
    }

    #[test]
    fn worker_defaults_to_one_thread_and_requires_cpu_and_memory_headroom() {
        let config = WorkerConfig::default();
        assert_eq!(config.max_threads, 1);
        let mut config = config.clone();
        config.worker_id = "worker-abc123".into();
        assert_eq!(ledger_operator(&config), "id:worker-abc123");
        let mut labelled = config.clone();
        labelled.operator = Some(config.worker_id.clone());
        assert_ne!(ledger_operator(&labelled), ledger_operator(&config), "a label cannot equal a worker's default domain");
        assert_eq!(config.max_load_percent, 35);
        assert_eq!(config.max_cache_bytes, 2 * 1024 * 1024 * 1024);
        assert!(config.smart_mode);
        assert!(resource_headroom_allows(
            35,
            2 * 1024 * 1024 * 1024,
            Some(1.0),
            4.0,
            Some(4 * 1024 * 1024 * 1024),
        ));
        assert!(!resource_headroom_allows(
            35,
            2 * 1024 * 1024 * 1024,
            Some(2.0),
            4.0,
            Some(8 * 1024 * 1024 * 1024),
        ));
        assert!(!resource_headroom_allows(
            35,
            2 * 1024 * 1024 * 1024,
            Some(1.0),
            4.0,
            Some(2 * 1024 * 1024 * 1024),
        ));
    }

    #[test]
    fn local_openai_endpoint_accepts_only_one_of_the_account_api_tokens() {
        let state = LocalApiState {
            profile: AccountProfile {
                api_url: "http://127.0.0.1:8788".into(),
                user_id: "user-test".into(),
                user_token: "user-token".into(),
                contributor_tokens: vec![],
                api_tokens: vec!["l0_api_first".into(), "l0_api_second".into()],
                client_key: "11".repeat(32),
            },
            coordinator_url: "http://127.0.0.1:8787".into(),
        };
        let mut headers = HttpHeaders::new();
        headers.insert("authorization", "Bearer l0_api_second".parse().unwrap());
        assert!(valid_local_api_key(&state, &headers));
        headers.insert(
            "authorization",
            "Bearer l0_user_not-an-api-key".parse().unwrap(),
        );
        assert!(!valid_local_api_key(&state, &headers));
    }

    #[test]
    fn private_task_ciphertext_is_authenticated_and_bound_to_task_identity() {
        let profile = AccountProfile {
            api_url: "http://127.0.0.1:8788".into(),
            user_id: "user-test".into(),
            user_token: "user-token".into(),
            contributor_tokens: vec![],
            api_tokens: vec!["l0_api_test".into()],
            client_key: "42".repeat(32),
        };
        let clear = serde_json::json!({"prompt":"private sentinel"});
        let envelope = seal_private_value(&profile, "task-1", "request", &clear).unwrap();
        assert_eq!(
            open_private_value(&profile, "task-1", "request", &envelope).unwrap(),
            clear
        );
        assert!(open_private_value(&profile, "task-2", "request", &envelope).is_err());
        assert!(open_private_value(&profile, "task-1", "result", &envelope).is_err());
        let mut tampered = envelope;
        let ciphertext = tampered["ciphertext"].as_str().unwrap().to_owned();
        let replacement = if ciphertext.starts_with('0') { '1' } else { '0' };
        tampered["ciphertext"] = format!("{replacement}{}", &ciphertext[1..]).into();
        assert!(open_private_value(&profile, "task-1", "request", &tampered).is_err());
    }

    #[test]
    fn schedule_gate_respects_weekday_time_and_pause() {
        let config = WorkerConfig {
            worker_id: "test".into(),
            schedule: vec![ScheduleWindow {
                days: vec!["Mon".into()],
                start: "09:00".into(),
                end: "17:00".into(),
            }],
            ..WorkerConfig::default()
        };
        let allowed = Local
            .with_ymd_and_hms(2026, 11, 16, 10, 0, 0)
            .single()
            .unwrap();
        let denied = Local
            .with_ymd_and_hms(2026, 11, 16, 18, 0, 0)
            .single()
            .unwrap();
        assert!(schedule_allows(&config, allowed));
        assert!(!schedule_allows(&config, denied));
        let mut paused = config;
        paused.paused = true;
        assert!(!schedule_allows(&paused, allowed));
    }
}
