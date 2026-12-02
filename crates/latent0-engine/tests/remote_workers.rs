//! Real loopback WebSocket workers executing the legacy Noise protected session protocol.

use latent0_engine::full::Session;
use latent0_engine::registry::{self, Store};
use latent0_client::{SessionConfig, WorkerEndpoint, WorkerTransportMode};
use latent0_proto::noise::NoiseIdentity;
use latent0_engine::node::{NodeConfig, PartyPool, serve_connection};
use std::path::PathBuf;
use std::sync::OnceLock;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|error| error.into_inner())
}

fn public() -> &'static latent0::model::PublicModel {
    static MODEL: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    MODEL.get_or_init(|| {
        latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap()
    })
}

#[test]
fn verified_full_model_inference_runs_across_two_pinned_websocket_workers() {
    two_worker_scenario(false);
}

/// S5: the worker assigned to slot 1 is already gone when the session starts (it left between
/// scheduling and connection). The session substitutes a worker requested from the scheduler
/// instead of failing.
#[test]
fn worker_unreachable_at_session_start_is_substituted_by_a_requested_spare() {
    two_worker_scenario(true);
}

/// Direct links: workers advertise a reachable address; the client connects to it instead of
/// the relay URL (here a relay URL with nothing behind it, so only the direct path can work), with
/// the same pinned Noise identity.
#[test]
fn advertised_direct_links_bypass_the_relay() {
    two_worker_scenario_with(false, true);
}

fn two_worker_scenario(dead_at_start: bool) {
    two_worker_scenario_with(dead_at_start, false)
}

fn two_worker_scenario_with(dead_at_start: bool, direct: bool) {
    let _guard = serial();
    let public = public();
    let root = std::env::temp_dir().join(format!(
        "latent0-remote-worker-test-{}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let registry_dir = root.join("registry");
    let store = Store::open(&registry_dir).unwrap();
    let cdn_dir = registry_dir.join("cdn");
    let signing_key =
        registry::load_or_create_signing_key(&registry_dir.join("coordinator-signing.key"))
            .unwrap();
    registry::register(
        &store,
        latent0::model::DEFAULT_MODEL_ID,
        true,
        false,
        "max:8388608",
        &signing_key,
    )
    .unwrap();
    let coordinator_public_key = registry::hex(store.public_key().unwrap().as_bytes());
    let mut endpoints = Vec::new();
    let mut servers = Vec::new();

    for party_id in 0..2 {
        let identity = NoiseIdentity::generate().unwrap();
        let identity_file = root.join(format!("worker-{party_id}.identity"));
        identity.save_to(&identity_file).unwrap();
        let public_key = identity.public;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let config = NodeConfig {
            identity_file,
            party_id,
            threads: 1,
            malicious: None,
            verified_worker_dir: Some(root.join(format!("remote-worker-{party_id}"))),
            coordinator_public_key: Some(coordinator_public_key.clone()),
            operator: Some(format!("remote-operator-{party_id}")),
            memory_limit_bytes: Some(2_000_000_000),
            cache_limit_bytes: Some(1_000_000_000),
            gpu: None,
            shared_cache_dir: None,
        };
        servers.push(std::thread::spawn(move || {
            let pool = PartyPool::new(config).unwrap();
            if direct {
                // a direct listener: the first connection presents a forged ticket and is
                // refused; the real client's session ticket is accepted
                let (socket, _) = listener.accept().unwrap();
                let refused = latent0_engine::node::serve_direct_connection(socket, &pool, &|t| t == "good-ticket");
                assert!(refused.is_err(), "a forged ticket must be refused");
                let (socket, _) = listener.accept().unwrap();
                latent0_engine::node::serve_direct_connection(socket, &pool, &|t| t == "good-ticket").unwrap();
            } else {
                let (socket, _) = listener.accept().unwrap();
                serve_connection(socket, &pool).unwrap();
            }
        }));
        if direct {
            // a relay-style URL nobody serves; the direct address is the real listener
            let relay_url = format!("ws://127.0.0.1:9/v1/workers/w{party_id}/session");
            latent0_engine::ss::set_direct_endpoints([(relay_url.clone(), format!("ws://{address}"))]);
            // an attacker who knows the direct address but holds no valid ticket
            let forged = {
                let (mut r, mut w) = latent0_proto::byte_stream::connect_noise_websocket_blocking(&format!("ws://{address}"), &public_key).unwrap();
                let _hello = r.recv_control().unwrap();
                w.send_control(latent0_proto::Control::Ticket { ticket: "forged".into() }).unwrap();
                r
            };
            drop(forged);
            latent0_engine::ss::set_relay_tickets([(relay_url.clone(), "good-ticket".to_string())]);
            endpoints.push(WorkerEndpoint { url: relay_url, identity_key: public_key });
        } else {
            endpoints.push(WorkerEndpoint {
                url: format!("ws://{address}/worker/{party_id}"),
                identity_key: public_key,
            });
        }
    }
    let direct_before = latent0_engine::ss::direct_links_used();

    let mut config = SessionConfig::new(2);
    config.verified_workers = true;
    config.registry_dir = Some(registry_dir);
    config.cdn_dir = Some(cdn_dir);
    config.workers_root = Some(root.join("client-workers"));
    config.ledger_dir = Some(root.join("ledgers"));
    config.worker_memory_limit_bytes = Some(2_000_000_000);
    config.worker_cache_limit_bytes = Some(1_000_000_000);
    config.worker_transport = WorkerTransportMode::WebSocket;
    let mut endpoints = endpoints;
    if dead_at_start {
        let real = endpoints[1].clone();
        let dead_port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        endpoints[1] = WorkerEndpoint { url: format!("ws://127.0.0.1:{dead_port}/worker/gone"), identity_key: NoiseIdentity::generate().unwrap().public };
        let offered = std::sync::Mutex::new(Some(real));
        config.spare_provider = Some(latent0_client::SpareProvider(std::sync::Arc::new(move |slot, _piece| {
            assert_eq!(slot, 1);
            Ok(offered.lock().unwrap().take())
        })));
    }
    config.worker_endpoints = endpoints;
    config.worker_threads = 1;
    let mut session = Session::start_shares_configured(public, config).unwrap();
    let ids = public.tokenize("Paris").unwrap();
    let __emb = session.embed(&ids).unwrap();
    let hidden = session
        .forward_fused(__emb, 0)
        .unwrap();
    let logits = session.lm_head(hidden.last().unwrap()).unwrap();
    let baseline = public
        .baseline_logits(&ids)
        .unwrap()
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let argmax = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .unwrap()
    };
    let max_error = baseline
        .iter()
        .zip(&logits)
        .map(|(left, right)| (*left as f64 - right).abs())
        .fold(0.0f64, f64::max);
    assert_eq!(
        argmax(&baseline),
        argmax(&logits.iter().map(|x| *x as f32).collect::<Vec<_>>())
    );
    assert!(max_error < 1e-2, "remote max logit error {max_error}");
    let run = session.finish().unwrap();
    let ss = run.secret_sharing.as_ref().unwrap();
    let verified = ss.verified.as_ref().unwrap();
    assert_eq!(verified.load_receipts_verified, 2);
    if dead_at_start {
        assert_eq!(verified.fresh_spares_requested, 1);
        assert!(verified.startup_substitutions.iter().any(|s| s.starts_with("slot 1: connect:")), "{:?}", verified.startup_substitutions);
    } else {
        assert!(verified.startup_substitutions.is_empty());
    }
    assert!(verified.receipts_verified > 0);
    assert_eq!(verified.receipts_rejected, 0);
    assert_eq!(verified.checkpoints as usize, ss.rounds);
    if direct {
        assert_eq!(latent0_engine::ss::direct_links_used() - direct_before, 2, "both workers reached directly");
    }
    for server in servers {
        server.join().unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn failed_remote_worker_is_replaced_by_a_fresh_pinned_endpoint() {
    replacement_scenario(false);
}

/// S5: no replacement configured when the session starts. When the worker dies, the client asks
/// the scheduler (`spare_provider`) for one: a first answer that is unreachable is skipped and
/// the client asks again; the second is pinned, ledger-admitted and takes over the slot.
#[test]
fn failed_remote_worker_is_replaced_by_a_spare_requested_at_failure_time() {
    replacement_scenario(true);
}

fn replacement_scenario(on_demand: bool) {
    let _guard = serial();
    let public = public();
    let root = std::env::temp_dir().join(format!(
        "latent0-remote-replacement-test-{}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let registry_dir = root.join("registry");
    let store = Store::open(&registry_dir).unwrap();
    let signing_key =
        registry::load_or_create_signing_key(&registry_dir.join("coordinator-signing.key"))
            .unwrap();
    registry::register(
        &store,
        latent0::model::DEFAULT_MODEL_ID,
        true,
        false,
        "max:8388608",
        &signing_key,
    )
    .unwrap();
    let coordinator_public_key = registry::hex(store.public_key().unwrap().as_bytes());

    let mut endpoints = Vec::new();
    let mut servers = Vec::new();
    // party 1's host departs mid-session (an in-process injected failure: its link drops)
    for (party_id, malicious) in [(0, None), (1, Some("die-after-15".to_string()))] {
        let identity = NoiseIdentity::generate().unwrap();
        let identity_file = root.join(format!("worker-{party_id}.identity"));
        identity.save_to(&identity_file).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let config = NodeConfig {
            identity_file,
            party_id,
            threads: 1,
            malicious,
            verified_worker_dir: Some(root.join(format!("remote-worker-{party_id}"))),
            coordinator_public_key: Some(coordinator_public_key.clone()),
            operator: Some(format!("remote-operator-{party_id}")),
            memory_limit_bytes: Some(2_000_000_000),
            cache_limit_bytes: Some(1_000_000_000),
            gpu: None,
            shared_cache_dir: None,
        };
        servers.push(std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let result = serve_connection(socket, &PartyPool::new(config).unwrap());
            if party_id == 0 {
                result.unwrap();
            } else {
                assert!(result.is_err(), "the injected first worker must exit");
            }
        }));
        endpoints.push(WorkerEndpoint {
            url: format!("ws://{address}/worker/{party_id}"),
            identity_key: identity.public,
        });
    }

    let replacement_identity = NoiseIdentity::generate().unwrap();
    let replacement_identity_file = root.join("replacement.identity");
    replacement_identity
        .save_to(&replacement_identity_file)
        .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let replacement_config = NodeConfig {
        identity_file: replacement_identity_file,
        party_id: 1,
        threads: 1,
        malicious: None,
        verified_worker_dir: Some(root.join("remote-worker-replacement")),
        coordinator_public_key: Some(coordinator_public_key),
        operator: Some("remote-operator-replacement".into()),
        memory_limit_bytes: Some(2_000_000_000),
        cache_limit_bytes: Some(1_000_000_000),
        gpu: None,
        shared_cache_dir: None,
    };
    servers.push(std::thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        serve_connection(socket, &PartyPool::new(replacement_config).unwrap()).unwrap();
    }));

    let mut config = SessionConfig::new(2);
    config.verified_workers = true;
    config.registry_dir = Some(registry_dir);
    config.cdn_dir = Some(root.join("registry/cdn"));
    config.workers_root = Some(root.join("client-workers"));
    config.ledger_dir = Some(root.join("ledgers"));
    config.worker_memory_limit_bytes = Some(2_000_000_000);
    config.worker_cache_limit_bytes = Some(1_000_000_000);
    config.worker_transport = WorkerTransportMode::WebSocket;
    config.worker_endpoints = endpoints;
    // first candidate is unreachable (a closed port): it must be skipped, not fatal (S5)
    let dead_port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let candidates = vec![
        WorkerEndpoint {
            url: format!("ws://127.0.0.1:{dead_port}/worker/gone"),
            identity_key: NoiseIdentity::generate().unwrap().public,
        },
        WorkerEndpoint {
            url: format!("ws://{address}/worker/replacement"),
            identity_key: replacement_identity.public,
        },
    ];
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    if on_demand {
        let asked = asked.clone();
        let pool = std::sync::Mutex::new(candidates);
        config.spare_provider = Some(latent0_client::SpareProvider(std::sync::Arc::new(move |slot, _piece| {
            asked.lock().unwrap().push(slot);
            let mut pool = pool.lock().unwrap();
            Ok((!pool.is_empty()).then(|| pool.remove(0)))
        })));
    } else {
        config.replacement_endpoints = candidates;
    }
    config.worker_threads = 1;
    let mut session = Session::start_shares_configured(public, config).unwrap();
    let ids = public.tokenize("Paris").unwrap();
    let __emb = session.embed(&ids).unwrap();
    let hidden = session
        .forward_fused(__emb, 0)
        .unwrap();
    let logits = session.lm_head(hidden.last().unwrap()).unwrap();
    let baseline = public
        .baseline_logits(&ids)
        .unwrap()
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let argmax = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .unwrap()
    };
    assert_eq!(
        argmax(&baseline),
        argmax(&logits.iter().map(|x| *x as f32).collect::<Vec<_>>())
    );
    let run = session.finish().unwrap();
    let ss = run.secret_sharing.as_ref().unwrap();
    let verified = ss.verified.as_ref().unwrap();
    assert!(
        verified
            .replacements
            .iter()
            .any(|replacement| { replacement.slot == 1 && replacement.reason.contains("exited") }),
        "{:?}",
        verified.replacements
    );
    assert!(
        verified.replacements.iter().any(|r| r.refused_candidates.iter().any(|c| c.starts_with("connect:"))),
        "the unreachable candidate must be recorded as skipped: {:?}",
        verified.replacements
    );
    assert!(verified.receipts_verified > 0);
    assert_eq!(verified.receipts_rejected, 0);
    assert_eq!(verified.checkpoints as usize, ss.rounds);
    if on_demand {
        assert_eq!(*asked.lock().unwrap(), vec![1, 1], "asked once per candidate, for the dead slot");
        assert_eq!(verified.fresh_spares_requested, 2);
    } else {
        assert!(asked.lock().unwrap().is_empty());
        assert_eq!(verified.fresh_spares_requested, 0);
    }
    for server in servers {
        server.join().unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}
