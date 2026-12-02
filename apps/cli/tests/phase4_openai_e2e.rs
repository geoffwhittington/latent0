//! Phase 4 Milestone F — End-to-End Real OpenAI-Compatible API & Streaming SSE Integration Test.
//!
//! Verifies that the production Latent0 HTTP server (`apps/cli/src/server.rs`) executes
//! REAL distributed 2PC public-key-bound LLM inference on `/v1/chat/completions` (both
//! non-streaming JSON and real `text/event-stream` SSE streaming), exposes session lifecycle
//! and operational dashboard telemetry WITHOUT ever leaking private payloads, and upholds
//! the strict `coordinator_payload_bytes == 0` invariant!

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use latent0_cli::server::{ServeOptions, ServeRole, build_router, create_state};
use latent0_pkshard::api_gateway::LocalDistributedCluster;
use latent0_pkshard::artifact::{
    CompiledModelManifest, compile_model_to_shards, load_or_create_publisher_key,
};
use latent0_pkshard::quant::QuantFormat;
use serde_json::{Value, json};
use std::path::PathBuf;
use tower::ServiceExt;
use uuid::Uuid;

fn ensure_smollm2_manifest() -> CompiledModelManifest {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.latent0-shards/smollm2-135m-2s");
    let mp = dir.join("manifest.json");
    if mp.exists() {
        if let Ok(b) = std::fs::read(&mp) {
            if let Ok(m) = serde_json::from_slice::<CompiledModelManifest>(&b) {
                if m.shards.iter().all(|s| s.file_path.exists()) {
                    return m;
                }
            }
        }
    }
    let sk = load_or_create_publisher_key(&dir.join("publisher.ed25519.key")).unwrap();
    compile_model_to_shards(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        2,
        QuantFormat::Q8RowZ64,
        &dir,
        &sk,
    )
    .unwrap()
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let st = resp.status();
    let hdrs = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (st, hdrs, body)
}

#[tokio::test]
async fn phase4_openai_chat_completions_non_streaming_sse_and_dashboard_privacy() {
    let dir = std::env::temp_dir().join(format!("latent0-p4-api-{}", Uuid::new_v4().simple()));
    let reg = dir.join("registry");
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(
        reg.join("aliases.json"),
        json!({"HuggingFaceTB/SmolLM2-135M-Instruct#pkshard": "sha256:real135m"}).to_string(),
    )
    .unwrap();

    let opts = ServeOptions {
        bind: "127.0.0.1:8080".parse().unwrap(),
        role: ServeRole::All,
        registry_dir: reg,
        state_path: dir.join("platform-state.json"),
        start_local_worker: true,
        desktop_mode: false,
        headless: true,
        allow_non_loopback: false,
    };
    let state = create_state(&opts).unwrap();

    // Attach real 4-worker persistent TCP cluster (2 independent MPC lanes x 2 shards!)
    let manifest = ensure_smollm2_manifest();
    let cluster = LocalDistributedCluster::boot_from_manifest(manifest, true, false).unwrap();
    state.pkshard_runtime.attach_cluster(cluster);
    let app = build_router(state);

    // Enable model & mint inference API token
    let (st, _, _) = send(
        &app,
        Request::post("/v1/models/manage/enable")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"model_id": "HuggingFaceTB/SmolLM2-135M-Instruct", "pool_slug": "personal"}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);

    let (st, _, tok_b) = send(
        &app,
        Request::post("/v1/tokens")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"label": "p4-app", "scopes": ["inference"]}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let tok_val: Value = serde_json::from_slice(&tok_b).unwrap();
    let api_token = tok_val["token"].as_str().unwrap().to_owned();

    // 1. Non-streaming OpenAI /v1/chat/completions -> MUST produce real distributed LLM output!
    let secret_canary = "What is the capital of France? Answer in one short sentence.";
    let (st, _, chat_b) = send(
        &app,
        Request::post("/v1/chat/completions")
            .header(header::AUTHORIZATION, format!("Bearer {api_token}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                    "messages": [{"role": "user", "content": secret_canary}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "stream": false
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "non-streaming failed: {}", String::from_utf8_lossy(&chat_b));
    let chat: Value = serde_json::from_slice(&chat_b).unwrap();
    let content = chat["choices"][0]["message"]["content"].as_str().unwrap();
    eprintln!("OpenAI /v1/chat/completions (non-stream): {content:?}");
    assert!(content.contains("Paris"), "expected real LLM answer containing Paris, got {content:?}");
    assert!(!content.contains("local verified placement"), "MUST NOT return placement-only stub!");
    assert_eq!(chat["latent0"]["backend"], "pk_sealed_mpc2p_v1");
    assert_eq!(chat["latent0"]["coordinator_payload_bytes"], 0);
    assert_eq!(chat["latent0"]["coordinator_decode_requests"], 0);
    assert_eq!(chat["latent0"]["worker_artifact_reloads"], 0);
    assert!(chat["latent0"]["receipts_verified"].as_u64().unwrap() > 0);

    // 2. Streaming OpenAI /v1/chat/completions (stream: true) -> real SSE chunks + [DONE]!
    let (st, hdrs, sse_b) = send(
        &app,
        Request::post("/v1/chat/completions")
            .header(header::AUTHORIZATION, format!("Bearer {api_token}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                    "messages": [{"role": "user", "content": "Say hello in three words."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        hdrs[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let sse_text = String::from_utf8_lossy(&sse_b);
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("[DONE]"));
    let mut streamed_assembled = String::new();
    for line in sse_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    streamed_assembled.push_str(c);
                }
            }
        }
    }
    eprintln!("OpenAI /v1/chat/completions (SSE streamed): {streamed_assembled:?}");
    assert!(!streamed_assembled.trim().is_empty());

    // 3. Operational Dashboard (/v1/dashboard/execution-paths): verifies telemetry & ZERO private payload leakage!
    let (st, _, dash_b) = send(
        &app,
        Request::get("/v1/dashboard/execution-paths")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let dash_str = String::from_utf8_lossy(&dash_b);
    assert!(!dash_str.contains(secret_canary), "SECURITY VIOLATION: dashboard leaked private prompt!");
    assert!(!dash_str.contains("Paris"), "SECURITY VIOLATION: dashboard leaked private completion!");
    let dash: Value = serde_json::from_slice(&dash_b).unwrap();
    assert_eq!(dash["coordinator_inference_payload_bytes"], 0);
    assert!(dash["workers"].as_array().unwrap().len() >= 4);
    assert!(dash["sessions"].as_array().unwrap().len() >= 2);

    // 4. Session lifecycle create + status + cancel endpoints
    let (st, _, cs_b) = send(
        &app,
        Request::post("/v1/sessions")
            .header(header::AUTHORIZATION, format!("Bearer {api_token}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"model": "HuggingFaceTB/SmolLM2-135M-Instruct"}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let cs: Value = serde_json::from_slice(&cs_b).unwrap();
    let sid = cs["session_id"].as_str().unwrap();

    let (st, _, can_b) = send(
        &app,
        Request::post(format!("/v1/sessions/{sid}/cancel"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let can: Value = serde_json::from_slice(&can_b).unwrap();
    assert_eq!(can["cancelled"], true);

    let _ = std::fs::remove_dir_all(&dir);
}
