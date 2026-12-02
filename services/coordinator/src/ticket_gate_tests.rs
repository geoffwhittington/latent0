//! Relay tickets (`latent0_proto::ticket`) at the coordinator: which routes a ticket opens,
//! for which worker and role. The MAC/expiry rules themselves are tested in the proto crate.

use super::*;
use latent0_proto::ticket::mint_ticket;
use tokio_tungstenite::tungstenite::Message as Ws;
use tower::ServiceExt;

const KEY: [u8; 32] = [7; 32];

fn worker_ticket(id: &str) -> String {
    mint_ticket(&KEY, id, "worker", 60, None)
}

fn client_ticket(id: &str) -> String {
    mint_ticket(&KEY, id, "client", 60, Some("session-1"))
}

fn ws_request(endpoint: &str, bearer: &str, role: &str) -> tokio_tungstenite::tungstenite::handshake::client::Request {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let mut request = endpoint.into_client_request().unwrap();
    request.headers_mut().insert("authorization", format!("Bearer {bearer}").parse().unwrap());
    request.headers_mut().insert("x-latent0-session-role", role.parse().unwrap());
    request
}

fn registration(id: &str) -> WorkerRegistration {
    WorkerRegistration {
        worker_id: id.into(),
        public_key: "ab".repeat(32),
        platform: "linux-x86_64".into(),
        capabilities: vec![],
        max_threads: 1,
        max_memory_bytes: 1,
        max_cache_bytes: 1,
        schedule: vec![],
        smart_mode: false,
        endpoint_url: "ws://127.0.0.1:1/x".into(),
    }
}

fn record(id: &str) -> WorkerRecord {
    WorkerRecord {
        registration: registration(id),
        heartbeat: Heartbeat { state: WorkerState::Registered, threads_in_use: 0, memory_bytes: 0, cache_bytes: 0, residency_shards: None },
        relay_connected: false,
        registered_at_unix_ms: 0,
        last_seen_unix_ms: 0,
        relay_rtt_ms: None,
    }
}

fn state_with(key: Option<[u8; 32]>) -> AppState {
    let mut state = AppState::new("master".into(), Arc::new(store::MemoryStore::default())).unwrap();
    state.ticket_key = key.map(|key| Arc::new(key.to_vec()));
    state.workers.write().unwrap().insert("w1".into(), record("w1"));
    state.workers.write().unwrap().insert("w2".into(), record("w2"));
    state
}

async fn serve(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, build_app(state)).await.unwrap() });
    (format!("ws://{address}/v1/workers/w1/session"), server)
}

async fn http(app: &Router, method: &str, uri: &str, bearer: &str, body: Option<String>) -> StatusCode {
    let mut builder = axum::http::Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {bearer}"));
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    app.clone()
        .oneshot(builder.body(axum::body::Body::from(body.unwrap_or_default())).unwrap())
        .await
        .unwrap()
        .status()
}

#[tokio::test]
async fn scoped_tickets_open_the_relay_for_one_worker_and_role_only() {
    let (endpoint, server) = serve(state_with(Some(KEY))).await;
    let (mut worker, _) = tokio_tungstenite::connect_async(ws_request(&endpoint, &worker_ticket("w1"), "worker"))
        .await
        .unwrap();
    let refused = |bearer: String, role: &'static str| {
        let endpoint = endpoint.clone();
        async move {
            let error = tokio_tungstenite::connect_async(ws_request(&endpoint, &bearer, role)).await.unwrap_err();
            assert!(error.to_string().contains("401"), "{role}: {error}");
        }
    };
    // cross-role: a worker ticket cannot pair as a client, a client ticket cannot open an
    // idle relay, and no ticket works for an unknown role
    refused(worker_ticket("w1"), "client").await;
    refused(client_ticket("w1"), "worker").await;
    refused(client_ticket("w1"), "observer").await;
    // cross-worker: tickets for w2 do not open w1's relay
    refused(client_ticket("w2"), "client").await;
    refused(worker_ticket("w2"), "worker").await;
    // minted under another key, and tampered (expiry and future-exp rejection are tested
    // in latent0_proto::ticket, which owns the clock handling)
    refused(mint_ticket(&[8; 32], "w1", "client", 60, None), "client").await;
    let mut tampered = client_ticket("w1");
    tampered.replace_range(8..9, if &tampered[8..9] == "A" { "B" } else { "A" });
    refused(tampered, "client").await;
    let (mut client, _) = tokio_tungstenite::connect_async(ws_request(&endpoint, &client_ticket("w1"), "client"))
        .await
        .unwrap();
    client.send(Ws::Binary(vec![9, 9].into())).await.unwrap();
    assert_eq!(worker.next().await.unwrap().unwrap(), Ws::Binary(vec![9, 9].into()));
    server.abort();
}

#[tokio::test]
async fn worker_tickets_register_and_heartbeat_only_their_own_worker() {
    let app = build_app(state_with(Some(KEY)));
    let body = |id: &str| Some(serde_json::to_string(&registration(id)).unwrap());
    let beat = || Some(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#.to_string());
    // own worker: register and heartbeat succeed
    assert_eq!(http(&app, "POST", "/v1/workers/register", &worker_ticket("w1"), body("w1")).await, StatusCode::OK);
    assert_eq!(http(&app, "POST", "/v1/workers/w1/heartbeat", &worker_ticket("w1"), beat()).await, StatusCode::NO_CONTENT);
    // cross-worker: a w1 ticket cannot register or heartbeat w2
    assert_eq!(http(&app, "POST", "/v1/workers/register", &worker_ticket("w1"), body("w2")).await, StatusCode::UNAUTHORIZED);
    assert_eq!(http(&app, "POST", "/v1/workers/w2/heartbeat", &worker_ticket("w1"), beat()).await, StatusCode::UNAUTHORIZED);
    // cross-role: a client ticket cannot register or heartbeat even its own worker
    assert_eq!(http(&app, "POST", "/v1/workers/register", &client_ticket("w1"), body("w1")).await, StatusCode::UNAUTHORIZED);
    assert_eq!(http(&app, "POST", "/v1/workers/w1/heartbeat", &client_ticket("w1"), beat()).await, StatusCode::UNAUTHORIZED);
    // master-token-only routes refuse every ticket
    for ticket in [worker_ticket("w1"), client_ticket("w1")] {
        assert_eq!(http(&app, "GET", "/v1/workers", &ticket, None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(http(&app, "GET", "/v1/workers/w1", &ticket, None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(http(&app, "DELETE", "/v1/workers/w1", &ticket, None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(http(&app, "GET", "/v1/cluster/state", &ticket, None).await, StatusCode::UNAUTHORIZED);
    }
    // the master token keeps working everywhere
    assert_eq!(http(&app, "GET", "/v1/workers", "master", None).await, StatusCode::OK);
    assert_eq!(http(&app, "POST", "/v1/workers/register", "master", body("w2")).await, StatusCode::OK);
}

#[tokio::test]
async fn without_a_ticket_key_tickets_are_refused() {
    let app = build_app(state_with(None));
    assert_eq!(
        http(&app, "POST", "/v1/workers/w1/heartbeat", &worker_ticket("w1"),
            Some(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#.into())).await,
        StatusCode::UNAUTHORIZED
    );
    let (endpoint, server) = serve(state_with(None)).await;
    let error = tokio_tungstenite::connect_async(ws_request(&endpoint, &worker_ticket("w1"), "worker"))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("401"));
    let _master = tokio_tungstenite::connect_async(ws_request(&endpoint, "master", "worker")).await.unwrap();
    server.abort();
}
