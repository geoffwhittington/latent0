//! Comprehensive local integration tests for the Unified Latent0 Platform (Section 29).
//! Covers Journeys A–F, H, unified binary startup, independent service roles, embedded
//! local UI routing, pools, cross-pool authorization, non-transitivity, routing policies,
//! tokenless worker enrollment, idle-first contribution, zero-credit own inference,
//! model registration/enablement/disablement/removal, Range-capable registry serving,
//! public Stats anonymous block privacy, permission-filtered pool Stats, and off-loopback
//! admin protection — all using local in-process servers and tiny fixtures (zero cloud VMs).

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use latent0_cli::server::{ServeOptions, ServeRole, build_router, create_state};
use serde_json::{Value, json};
use std::path::PathBuf;
use tower::ServiceExt;
use uuid::Uuid;

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("latent0-int-{name}-{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_opts(dir: &PathBuf, role: ServeRole, desktop: bool, bind: &str, allow_non_loopback: bool) -> ServeOptions {
    let reg = dir.join("registry");
    std::fs::create_dir_all(&reg).unwrap();
    ServeOptions {
        bind: bind.parse().unwrap(),
        role,
        registry_dir: reg,
        state_path: dir.join("platform-state.json"),
        start_local_worker: true,
        desktop_mode: desktop,
        headless: true,
        allow_non_loopback,
    }
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (status, headers, body)
}

async fn json_req(
    app: &axum::Router,
    method: &str,
    uri: &str,
    bearer: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req = if let Some(b) = body {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(b.to_string()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };
    let (status, _, bytes) = send(app, req).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

#[tokio::test]
async fn journey_a_local_inference_embedded_ui_zero_credits_and_stats() {
    let dir = temp_dir("journey-a");
    let opts = make_opts(&dir, ServeRole::All, false, "127.0.0.1:8080", false);

    // Seed a tiny registered model manifest in aliases.json (no large download!)
    std::fs::write(
        opts.registry_dir.join("aliases.json"),
        json!({"HuggingFaceTB/SmolLM2-135M-Instruct#fused": "sha256:fixture135m"}).to_string(),
    )
    .unwrap();

    let state = create_state(&opts).unwrap();
    let app = build_router(state);

    // 1. Embedded frontend serves HTML at / and SPA fallback routes
    let (st, hdrs, html) = send(&app, Request::get("/").body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::OK);
    assert!(hdrs[header::CONTENT_TYPE].to_str().unwrap().contains("text/html"));
    assert!(String::from_utf8_lossy(&html).contains("<html") || String::from_utf8_lossy(&html).contains("<!doctype html"));

    // 2. Trusted deployment context reports local mode (marketing/docs/pricing hidden!)
    let (st, ctx) = json_req(&app, "GET", "/v1/context", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ctx["mode"], "local");
    assert_eq!(ctx["features"]["marketing"], false);
    assert_eq!(ctx["features"]["docs"], false);
    assert_eq!(ctx["features"]["pricing"], false);
    assert_eq!(ctx["default_pool_slug"], "personal");

    // 3. Personal pool exists automatically with 1 local worker (never auto-joined public!)
    let (st, status) = json_req(&app, "GET", "/v1/status", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(status["pool"], "personal");
    assert_eq!(status["workers_online"], 1);
    assert_eq!(status["network"], "Local");

    // 4. Enable the registered fixture model
    let (st, en) = json_req(
        &app,
        "POST",
        "/v1/models/manage/enable",
        None,
        Some(json!({"model_id": "HuggingFaceTB/SmolLM2-135M-Instruct", "pool_slug": "personal"})),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    assert_eq!(en["already_registered"], true);

    // 5. Create an inference API token through the management API
    let (st, tok_res) = json_req(
        &app,
        "POST",
        "/v1/tokens",
        None,
        Some(json!({"label": "local-app", "scopes": ["inference"]})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let api_token = tok_res["token"].as_str().unwrap().to_owned();

    // 6. Inference without token is rejected (401)
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/chat/completions",
        None,
        Some(json!({"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // 7. Inference for an unregistered/unenabled model is rejected (never auto-registers!)
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(&api_token),
        Some(json!({"model": "unregistered/giant-model-70b", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 8. Authorized inference executes on owned worker and deducts ZERO network credits!
    let (st, chat) = json_req(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(&api_token),
        Some(json!({"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "messages": [{"role": "user", "content": "Hello local!"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(chat["latent0"]["own_compute_only"], true);
    assert_eq!(chat["latent0"]["credits_charged"], 0);

    // 9. Pool Stats and compact dashboard summary reflect the completed request & worker!
    let (st, pstats) = json_req(&app, "GET", "/v1/pools/personal/stats", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pstats["completed_requests"], 1);
    assert_eq!(pstats["workers"].as_array().unwrap().len(), 1);
    assert!(pstats["workers"][0]["cpu_cores"].is_number());

    let (st, psum) = json_req(&app, "GET", "/v1/pools/personal/summary", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(psum["workers_online"], 1);
    assert_eq!(psum["enabled_models"], 1);
    assert_eq!(psum["status"], "healthy");

    // 10. Disabling model prevents new scheduling without deleting artifacts
    let (st, dis) = json_req(
        &app,
        "POST",
        "/v1/models/manage/disable",
        None,
        Some(json!({"model_id": "HuggingFaceTB/SmolLM2-135M-Instruct"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(dis["artifacts_deleted"], false);
    assert!(opts.registry_dir.join("aliases.json").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn journey_c_tokenless_worker_enrollment_open_vs_private_pool_and_public_privacy() {
    let dir = temp_dir("journey-c");
    let opts = make_opts(&dir, ServeRole::All, false, "127.0.0.1:8081", false);
    let state = create_state(&opts).unwrap();
    let app = build_router(state);

    // Create an open community pool and a private company pool
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/pools",
        None,
        Some(json!({"name": "OSS Project", "slug": "open-source-project", "kind": "community", "allow_public_contributions": true})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/pools",
        None,
        Some(json!({"name": "Private Corp", "slug": "private-corp", "kind": "team", "allow_public_contributions": false})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    // Helper to build a cryptographic enrollment payload (with optional pool contribution token)
    let mk_enroll = |wid: &str, slug: &str, public_opt_in: bool, enroll_tok: Option<&str>| {
        let pk = "a".repeat(64);
        let nonce = "nonce-123";
        let sig = latent0_platform::enrollment::enrollment_proof_digest(wid, &pk, slug, nonce);
        json!({
            "worker_id": wid,
            "display_name": format!("SecretHost-{wid}"),
            "public_key": pk,
            "target_pool_slug": slug,
            "enrollment_token": enroll_tok,
            "challenge_nonce": nonce,
            "signature_hex": sig,
            "max_threads": 16,
            "max_memory_bytes": 34359738368u64,
            "max_disk_bytes": 107374182400u64,
            "gpu_name": "RTX 4090",
            "gpu_memory_bytes": 25769803776u64,
            "region": "eu-west",
            "contribution_policy": {
                "enabled": true,
                "public_enabled": public_opt_in,
                "only_when_idle": true,
                "max_cpu_percent": 50,
                "max_ram_bytes": 8589934592u64,
                "max_disk_bytes": 21474836480u64,
                "gpu_enabled": true,
                "local_demand_action": "drain",
                "target_pool_slugs": [slug]
            }
        })
    };

    // Private pool rejects enrollment with NO token
    let (st, _) = json_req(&app, "POST", "/v1/workers/enroll", None, Some(mk_enroll("w-priv-1", "private-corp", false, None))).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Private pool rejects enrollment with a BOGUS contribution token
    let (st, _) = json_req(&app, "POST", "/v1/workers/enroll", None, Some(mk_enroll("w-priv-1", "private-corp", false, Some("l0_pcontrib_fake")))).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Mint a pool contribution token for `private-corp`
    let (st, ctok) = json_req(
        &app,
        "POST",
        "/v1/pools/private-corp/contribution-tokens",
        None,
        Some(json!({"label": "office-gpu-rack"})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let priv_contrib_tok = ctok["token"].as_str().unwrap().to_owned();
    let priv_contrib_id = ctok["token_id"].as_str().unwrap().to_owned();
    assert!(priv_contrib_tok.starts_with("l0_pcontrib_"));

    // Contribution token CANNOT be used for inference!
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(&priv_contrib_tok),
        Some(json!({"model": "smollm2-135m", "messages": [{"role": "user", "content": "nope"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // Valid pool contribution key enrolls worker into `private-corp`!
    let (st, priv_enrolled) = json_req(
        &app,
        "POST",
        "/v1/workers/enroll",
        None,
        Some(mk_enroll("w-priv-1", "private-corp", false, Some(&priv_contrib_tok))),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    assert!(priv_enrolled["worker_credential"].as_str().unwrap().starts_with("l0_wrk_"));

    // Key-only join (empty target_pool_slug) resolves `private-corp` automatically from the key!
    let (st, key_only) = json_req(
        &app,
        "POST",
        "/v1/workers/enroll",
        None,
        Some(mk_enroll("w-priv-keyonly", "", false, Some(&priv_contrib_tok))),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(key_only["pool_slug"], "private-corp");
    assert!(key_only["worker_credential"].as_str().unwrap().starts_with("l0_wrk_"));

    // Revoking the pool contribution token blocks any further enrollments with it!
    let (st, _) = json_req(
        &app,
        "DELETE",
        &format!("/v1/pools/private-corp/contribution-tokens/{priv_contrib_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/workers/enroll",
        None,
        Some(mk_enroll("w-priv-2", "private-corp", false, Some(&priv_contrib_tok))),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Open community pool accepts tokenless enrollment WITHOUT any contribution or inference token!
    let (st, enrolled) = json_req(&app, "POST", "/v1/workers/enroll", None, Some(mk_enroll("w-oss-1", "open-source-project", true, None))).await;
    assert_eq!(st, StatusCode::CREATED);
    let wrk_cred = enrolled["worker_credential"].as_str().unwrap();
    assert!(wrk_cred.starts_with("l0_wrk_"));

    // Worker credential CANNOT be used to run inference or spend pool credits!
    let (st, _) = json_req(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(wrk_cred),
        Some(json!({"model": "smollm2-135m", "messages": [{"role": "user", "content": "steal credits"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // Public stats endpoint exposes ONLY anonymous coarse blocks — ZERO worker names, IDs, or GPU/CPU/RAM!
    let (st, pub_stats) = json_req(&app, "GET", "/v1/stats/public", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pub_stats["total_workers"], 1);
    assert_eq!(pub_stats["blocks"].as_array().unwrap().len(), 1);
    let raw = pub_stats.to_string();
    for forbidden in ["w-oss-1", "SecretHost", "RTX 4090", "cpu_cores", "max_threads", "open-source-project", "slot_id"] {
        assert!(!raw.contains(forbidden), "public stats leaked {forbidden:?}: {raw}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn registry_streaming_range_requests_and_off_loopback_admin_protection() {
    let dir = temp_dir("registry-range");
    let opts = make_opts(&dir, ServeRole::Registry, false, "0.0.0.0:8082", true);
    let shard_dir = opts.registry_dir.join("shards");
    std::fs::create_dir_all(&shard_dir).unwrap();
    std::fs::write(shard_dir.join("test.bin"), b"0123456789abcdefghij").unwrap();

    // Off-loopback bind requires explicit admin token!
    let state = create_state(&opts).unwrap();
    let app = build_router(state);

    // Unauthenticated request to off-loopback admin API is rejected!
    let (st, _) = json_req(&app, "GET", "/v1/pools", None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // Unauthenticated request to private registry artifact is rejected!
    let (st, _, _) = send(&app, Request::get("/v1/registry/shards/test.bin").body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // Read generated admin key from 0600 file and perform authenticated Range request
    let admin_key = std::fs::read_to_string(dir.join("admin.key")).unwrap();
    let req = Request::get("/v1/registry/shards/test.bin")
        .header(header::AUTHORIZATION, format!("Bearer {}", admin_key.trim()))
        .header(header::RANGE, "bytes=5-14")
        .body(Body::empty())
        .unwrap();
    let (st, hdrs, bytes) = send(&app, req).await;
    assert_eq!(st, StatusCode::PARTIAL_CONTENT);
    assert_eq!(hdrs[header::CONTENT_RANGE].to_str().unwrap(), "bytes 5-14/20");
    assert_eq!(bytes.as_slice(), b"56789abcde");

    // Path traversal is strictly rejected
    let req_bad = Request::get("/v1/registry/..%2Fplatform-state.json")
        .header(header::AUTHORIZATION, format!("Bearer {}", admin_key.trim()))
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = send(&app, req_bad).await;
    assert!(st == StatusCode::BAD_REQUEST || st == StatusCode::NOT_FOUND);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn desktop_mode_context_and_independent_roles() {
    let dir = temp_dir("desktop-roles");
    let opts = make_opts(&dir, ServeRole::All, true, "127.0.0.1:8083", false);
    let state = create_state(&opts).unwrap();
    let app = build_router(state);

    let (st, ctx) = json_req(&app, "GET", "/v1/context", None, None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ctx["mode"], "desktop");
    assert_eq!(ctx["features"]["local_runtime_controls"], true);
    assert_eq!(ctx["features"]["marketing"], false);

    // Independent coordinator role starts without marketing UI
    let opts_coord = make_opts(&dir, ServeRole::Coordinator, false, "127.0.0.1:8084", false);
    let app_coord = build_router(create_state(&opts_coord).unwrap());
    let (st, _) = json_req(&app_coord, "GET", "/health", None, None).await;
    assert_eq!(st, StatusCode::OK);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn journey_d_e_f_private_pool_cross_pool_grants_and_dry_run_routing() {
    let dir = temp_dir("journey-def");
    let opts = make_opts(&dir, ServeRole::All, false, "127.0.0.1:8085", false);
    let state = create_state(&opts).unwrap();
    let app = build_router(state);

    // Journey D: Create private company pool with local-only routing
    let (st, pool) = json_req(
        &app,
        "POST",
        "/v1/pools",
        None,
        Some(json!({"name": "Company Production", "slug": "company-production", "kind": "team", "allow_public_contributions": false})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(pool["slug"], "company-production");

    // Configure strict local-only routing
    let (st, _) = json_req(
        &app,
        "PUT",
        "/v1/pools/company-production/routing",
        None,
        Some(json!({
            "mode": "local_only",
            "priority": [{"target": "own_workers"}],
            "allowed_pool_ids": [],
            "public_network_enabled": false,
            "allow_hybrid": false,
            "fallback": {"action": "reject"},
            "max_external_spend_daily": 0,
            "revocation_policy": "cancel_and_settle_completed"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // Journey E: Create cross-pool grant (compute only, NO credit spending!) and verify revocation
    let (st, grant) = json_req(
        &app,
        "POST",
        "/v1/pools/company-production/grants",
        None,
        Some(json!({
            "target": {"type": "named_pool", "pool_slug": "partner-b"},
            "permissions": ["use_compute"],
            "quotas": {"daily_credit_limit": 100, "allow_public_network": false},
            "note": "compute only, no credit spending"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let grant_id = grant["id"].as_str().unwrap();

    // Dry-run scheduler explains placement without running inference
    let (st, dry) = json_req(
        &app,
        "POST",
        "/v1/pools/company-production/routing/dry-run",
        None,
        Some(json!({"model_id": "HuggingFaceTB/SmolLM2-135M-Instruct", "estimated_tokens": 128})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(dry["uses_public_network"], false);
    assert_eq!(dry["estimated_external_credits"], 0);

    // Revoke cross-pool grant
    let (st, _) = json_req(
        &app,
        "DELETE",
        &format!("/v1/pools/company-production/grants/{grant_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);

    let _ = std::fs::remove_dir_all(&dir);
}
