//! Multi-instance coordinator tests: real axum servers on loopback, real WebSocket relays,
//! real end-to-end Noise sessions through `latent0_proto` connect helpers.

use super::*;
use latent0_proto::byte_stream::{RelayConnectOptions, RetryPolicy};
use std::io::{Read, Write};

const TOKEN: &str = "cluster-token";

struct Instance {
    url: String,
    state: AppState,
    cluster: Arc<Cluster>,
    runtime: tokio::runtime::Runtime,
}

fn bind() -> (std::net::TcpListener, String) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    (listener, url)
}

fn start(listener: std::net::TcpListener, url: &str, peers: &[String], epoch: u64) -> Instance {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let mut state = AppState::new(TOKEN.into(), Arc::new(store::MemoryStore::default())).unwrap();
    let cluster = Arc::new(
        Cluster::new(cluster::ClusterConfig {
            self_url: url.into(),
            view: cluster::View::new(epoch, peers).unwrap(),
            token: TOKEN.into(),
            lease_ttl: Duration::from_millis(1_000),
            probe_interval: Duration::from_millis(50),
            handoff_grace: Duration::from_millis(100),
            drain_timeout: Duration::from_millis(3_000),
        })
        .unwrap(),
    );
    state.cluster = Some(Arc::clone(&cluster));
    {
        let _guard = runtime.enter();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let app = build_app(state.clone());
        runtime.spawn(async move { axum::serve(listener, app).await.unwrap() });
        spawn_cluster_tasks(state.clone());
    }
    Instance {
        url: url.into(),
        state,
        cluster,
        runtime,
    }
}

fn cluster_of(n: usize) -> Vec<Instance> {
    let bound: Vec<_> = (0..n).map(|_| bind()).collect();
    let peers: Vec<String> = bound.iter().map(|(_, url)| url.clone()).collect();
    let instances: Vec<_> = bound
        .into_iter()
        .map(|(listener, url)| start(listener, &url, &peers, 1))
        .collect();
    wait_until("fence clear on every instance", || {
        instances
            .iter()
            .all(|i| i.cluster.status_json()["fence_clear"] == serde_json::json!(true))
    });
    instances
}

fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    for _ in 0..300 {
        if condition() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("timed out waiting for: {what}");
}

fn id_owned_by(view: &[String], owner: &str) -> String {
    (0..)
        .map(|i| format!("worker-{i}"))
        .find(|id| cluster::hrw_owner(view.iter().map(String::as_str), id) == Some(owner))
        .unwrap()
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().redirects(0).build()
}

fn status_of(result: Result<ureq::Response, ureq::Error>) -> (u16, Option<String>) {
    match result {
        Ok(response) => (response.status(), response.header("location").map(str::to_owned)),
        Err(ureq::Error::Status(code, response)) => (code, response.header("location").map(str::to_owned)),
        Err(error) => panic!("transport error: {error}"),
    }
}

fn registration(id: &str, key_hex: &str) -> serde_json::Value {
    serde_json::json!({
        "worker_id": id, "public_key": key_hex, "platform": "linux-x86_64",
        "capabilities": ["verified-shards"], "max_threads": 2, "max_memory_bytes": 1024,
        "max_cache_bytes": 2048, "schedule": [], "smart_mode": false,
        "endpoint_url": "ws://127.0.0.1:1/v1/workers/x/session"
    })
}

/// Registers at `entry`, following one redirect by hand, the way an HTTP client applying
/// the `latent0_proto::cluster` trust rule would.
fn register(entry: &str, id: &str, key_hex: &str) -> String {
    let body = registration(id, key_hex).to_string();
    let post = |url: &str| {
        agent()
            .post(url)
            .set("authorization", &format!("Bearer {TOKEN}"))
            .set("content-type", "application/json")
            .send_string(&body)
    };
    let (status, location) = status_of(post(&format!("{entry}/v1/workers/register")));
    match status {
        200 => entry.to_owned(),
        307 => {
            let location = location.unwrap();
            assert_eq!(status_of(post(&location)).0, 200);
            location.trim_end_matches("/v1/workers/register").to_owned()
        }
        other => panic!("register returned {other}"),
    }
}

fn session_url(base: &str, id: &str) -> String {
    format!("{}/v1/workers/{id}/session", base.replacen("http://", "ws://", 1))
}

fn options() -> RelayConnectOptions {
    RelayConnectOptions {
        trusted_peers: vec![],
        retry: RetryPolicy {
            max_attempts: 60,
            initial_backoff: Duration::from_millis(20),
            max_backoff: Duration::from_millis(200),
        },
    }
}

fn identity() -> (latent0_proto::noise::NoiseIdentity, String) {
    let identity = latent0_proto::noise::NoiseIdentity::generate().unwrap();
    let hex = identity.public.iter().map(|b| format!("{b:02x}")).collect();
    (identity, hex)
}

/// A relay worker slot: connect (following redirects, retrying transient failures), echo
/// one client session until EOF, reconnect. Mirrors `services/worker`'s relay loop.
fn spawn_echo_worker(
    endpoint: String,
    identity: latent0_proto::noise::NoiseIdentity,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let Ok((mut reader, mut writer)) =
                latent0_proto::byte_stream::connect_relay_worker_with(&endpoint, TOKEN, &identity, &options())
            else {
                // closed idle relay / failed handshake: reconnect, as the real worker does
                std::thread::sleep(Duration::from_millis(20));
                continue;
            };
            let mut buffer = [0u8; 64];
            loop {
                match reader.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if writer.write_all(&buffer[..n]).is_err() {
                            break;
                        }
                    }
                }
            }
        }
    })
}

fn echo(
    link: &mut (
        latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
        latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
    ),
    payload: &[u8],
) {
    link.1.write_all(payload).unwrap();
    let mut reply = vec![0u8; payload.len()];
    link.0.read_exact(&mut reply).unwrap();
    assert_eq!(reply, payload);
}

fn client(entry: &str, id: &str, key: &[u8; 32]) -> (
    latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
) {
    latent0_proto::byte_stream::connect_relay_client_with(&session_url(entry, id), TOKEN, key, &options())
        .unwrap()
}

#[test]
fn wrong_instance_redirects_worker_and_client_and_frames_relay_end_to_end() {
    let instances = cluster_of(2);
    let (a, b) = (&instances[0], &instances[1]);
    let view = a.cluster.view().peers;
    let id = id_owned_by(&view, &b.url);
    let (worker_identity, key_hex) = identity();
    let public = worker_identity.public;

    // Plain HTTP registration at the non-owner: 307 to the owner, then accepted there.
    assert_eq!(register(&a.url, &id, &key_hex), b.url);
    // The owner replicates the record to its peer.
    wait_until("replica on A", || a.state.workers.read().unwrap().contains_key(&id));

    // The worker dials A (wrong instance) and is redirected to B.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker = spawn_echo_worker(session_url(&a.url, &id), worker_identity, Arc::clone(&stop));
    wait_until("idle relay at owner B", || {
        b.runtime.block_on(async { b.state.waiting_workers.lock().await.contains_key(&id) })
    });
    assert!(a.runtime.block_on(async { !a.state.waiting_workers.lock().await.contains_key(&id) }));
    assert!(b.cluster.lease(&id).is_some());
    assert!(a.cluster.lease(&id).is_none());

    // A client through A is redirected to B; Noise frames relay end to end.
    let mut link = client(&a.url, &id, &public);
    echo(&mut link, b"private data through the non-owner URL");

    // The worker listing on A aggregates the owner's live record.
    let listed: Vec<serde_json::Value> = serde_json::from_str(
        &agent()
            .get(&format!("{}/v1/workers", a.url))
            .set("authorization", &format!("Bearer {TOKEN}"))
            .call()
            .unwrap()
            .into_string()
            .unwrap(),
    )
    .unwrap();
    let record = listed.iter().find(|r| r["registration"]["worker_id"] == id.as_str()).unwrap();
    assert_eq!(listed.iter().filter(|r| r["registration"]["worker_id"] == id.as_str()).count(), 1);
    assert_eq!(record["relay_connected"], serde_json::json!(true));

    // Heartbeat at the non-owner: 307 (method and body preserved) to the owner.
    let (status, location) = status_of(
        agent()
            .post(&format!("{}/v1/workers/{id}/heartbeat", a.url))
            .set("authorization", &format!("Bearer {TOKEN}"))
            .set("content-type", "application/json")
            .send_string(r#"{"state":"busy","threads_in_use":1,"memory_bytes":1,"cache_bytes":1}"#),
    );
    assert_eq!(status, 307);
    assert_eq!(location.unwrap(), format!("{}/v1/workers/{id}/heartbeat", b.url));

    stop.store(true, Ordering::Relaxed);
    drop(link);
    // unblock the worker's next idle relay
    b.runtime.block_on(close_idle_relays(&b.state, &id));
    worker.join().unwrap();
}

#[test]
fn redirect_loops_are_cut_by_the_server_hop_limit() {
    let instances = cluster_of(2);
    let (a, b) = (&instances[0], &instances[1]);
    let id = id_owned_by(&a.cluster.view().peers, &b.url);
    let get = |hops: &str| {
        status_of(
            agent()
                .get(&format!("{}/v1/workers/{id}", a.url))
                .set("authorization", &format!("Bearer {TOKEN}"))
                .set(cluster::REDIRECT_HOPS_HEADER, hops)
                .call(),
        )
    };
    assert_eq!(get("0").0, 307);
    assert_eq!(get("2").0, 307);
    assert_eq!(get("3").0, 508);
    // WebSocket upgrades too
    let error = latent0_proto::byte_stream::connect_relay_client_with(
        &session_url(&a.url, &id),
        "wrong-token",
        &[0; 32],
        &RelayConnectOptions { trusted_peers: vec![], retry: RetryPolicy::NONE },
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("401"), "auth precedes routing: {error}");
}

#[test]
fn single_instance_mode_has_no_cluster_surface() {
    let app = build_app(AppState::new(TOKEN.into(), Arc::new(store::MemoryStore::default())).unwrap());
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let response = runtime.block_on(async {
        use tower::ServiceExt;
        app.oneshot(
            axum::http::Request::builder()
                .uri("/v1/cluster/state")
                .header("authorization", format!("Bearer {TOKEN}"))
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
    });
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

/// The owner of a worker leaves (drain on SIGTERM, or removal by a new view epoch) while
/// a session is in flight: the in-flight session keeps relaying, the idle relay is closed,
/// the worker re-homes to the other instance through the redirect/backoff path, and a new
/// client session (entering through the old owner's URL) succeeds.
fn owner_leaves_mid_run(remove_by_view: bool) {
    let instances = cluster_of(2);
    let (a, b) = (&instances[0], &instances[1]);
    let id = id_owned_by(&a.cluster.view().peers, &a.url);
    let (worker_identity, key_hex) = identity();
    let public = worker_identity.public;
    assert_eq!(register(&b.url, &id, &key_hex), a.url);

    // Two relay slots, so one can serve an in-flight session while the other re-homes.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let identity_path = std::env::temp_dir().join(format!(
        "latent0-coordinator-cluster-{}-{}-{}.identity",
        std::process::id(),
        remove_by_view as u8,
        now_ms()
    ));
    worker_identity.save_to(&identity_path).unwrap();
    let slot_identity = latent0_proto::noise::NoiseIdentity::load_from(&identity_path).unwrap();
    std::fs::remove_file(&identity_path).unwrap();
    let workers = vec![
        spawn_echo_worker(session_url(&a.url, &id), worker_identity, Arc::clone(&stop)),
        spawn_echo_worker(session_url(&a.url, &id), slot_identity, Arc::clone(&stop)),
    ];
    wait_until("two idle relays at A", || {
        a.runtime.block_on(async { a.state.waiting_workers.lock().await.get(&id).map_or(0, Vec::len) == 2 })
    });
    let mut in_flight = client(&b.url, &id, &public);
    echo(&mut in_flight, b"before the handoff");

    if remove_by_view {
        // Scale-down: the operator installs epoch 2 without A on B; A learns it by probing.
        let response = agent()
            .post(&format!("{}/v1/cluster/view", b.url))
            .set("content-type", "application/json")
            .set("authorization", &format!("Bearer {TOKEN}"))
            .send_string(&serde_json::json!({"epoch": 2, "peers": [b.url]}).to_string())
            .unwrap();
        assert_eq!(response.status(), 200);
        wait_until("A adopts epoch 2", || a.cluster.epoch() == 2);
    } else {
        a.cluster.begin_drain();
    }

    // The idle relay re-homes to B; A keeps no lease.
    wait_until("worker re-homed to B", || {
        b.runtime.block_on(async { b.state.waiting_workers.lock().await.contains_key(&id) })
            && b.cluster.lease(&id).is_some()
    });
    assert!(a.cluster.lease(&id).is_none());
    assert!(a.runtime.block_on(async { !a.state.waiting_workers.lock().await.contains_key(&id) }));

    // The in-flight session on A was not cut.
    echo(&mut in_flight, b"after the handoff, still on A");

    // A new client entering through A's URL is redirected to B and succeeds.
    let mut fresh = client(&a.url, &id, &public);
    echo(&mut fresh, b"new session after re-homing");

    if !remove_by_view {
        // The drain completes once the in-flight session ends.
        drop(in_flight);
        a.runtime.block_on(drain(&a.state, &a.cluster));
        assert!(a.runtime.block_on(async { a.state.relay_cancellations.lock().await.is_empty() }));
    } else {
        drop(in_flight);
    }
    stop.store(true, Ordering::Relaxed);
    drop(fresh);
    for _ in 0..2 {
        b.runtime.block_on(close_idle_relays(&b.state, &id));
        a.runtime.block_on(close_idle_relays(&a.state, &id));
        std::thread::sleep(Duration::from_millis(100));
    }
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn drained_owner_hands_workers_over_and_new_sessions_succeed() {
    owner_leaves_mid_run(false);
}

#[test]
fn owner_removed_by_new_view_epoch_hands_workers_over() {
    owner_leaves_mid_run(true);
}

#[test]
fn drain_timeout_force_closes_in_flight_sessions() {
    let instances = cluster_of(2);
    let (a, b) = (&instances[0], &instances[1]);
    let id = id_owned_by(&a.cluster.view().peers, &a.url);
    let (worker_identity, key_hex) = identity();
    let public = worker_identity.public;
    register(&a.url, &id, &key_hex);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(true));
    // stop=true: the slot serves exactly one session and exits
    let (tx, rx) = std::sync::mpsc::channel();
    let endpoint = session_url(&a.url, &id);
    let worker = std::thread::spawn(move || {
        let (mut reader, mut writer) =
            latent0_proto::byte_stream::connect_relay_worker_with(&endpoint, TOKEN, &worker_identity, &options()).unwrap();
        let mut buffer = [0u8; 8];
        let n = reader.read(&mut buffer).unwrap();
        writer.write_all(&buffer[..n]).unwrap();
        // hold the session open until the coordinator cuts it
        let cut = reader.read(&mut buffer);
        tx.send(cut.map(|n| n == 0).unwrap_or(true)).unwrap();
    });
    let mut link = client(&b.url, &id, &public);
    echo(&mut link, b"x");
    let started = std::time::Instant::now();
    a.runtime.block_on(drain(&a.state, &a.cluster));
    assert!(started.elapsed() >= Duration::from_millis(2_900), "drain returned before its timeout");
    assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), "in-flight session was not closed");
    worker.join().unwrap();
    drop((link, stop));
}
