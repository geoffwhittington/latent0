//! MB slicing end to end: SmolLM2-135M registered with 1 MiB shards; every party's piece is
//! served by 3 untrusted cells (in-process hosts behind real loopback WebSockets), each holding
//! and computing only one output-row slice of every op. Verified mode: receipts per cell,
//! Freivalds on every round, per-slice attribution of a cheating cell.

use latent0_client::{SessionConfig, WorkerEndpoint, WorkerTransportMode};
use latent0_engine::full::Session;
use latent0_engine::node::{NodeConfig, PartyPool, serve_connection};
use latent0_engine::registry::{self, Store};
use latent0_proto::noise::NoiseIdentity;
use std::sync::OnceLock;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn public() -> &'static latent0::model::PublicModel {
    static MODEL: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    MODEL.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

/// One registry with small shards, shared by the tests of this file.
fn registry_root() -> &'static (std::path::PathBuf, String) {
    static ROOT: OnceLock<(std::path::PathBuf, String)> = OnceLock::new();
    ROOT.get_or_init(|| {
        // the registry here is ~4.4 GB and /tmp is often RAM-backed: remove leftovers of earlier
        // runs whose process is gone (a static root is never dropped, so each run leaked one)
        if let Ok(rd) = std::fs::read_dir(std::env::temp_dir()) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(pid) = name.strip_prefix("latent0-sliced-test-") {
                    if pid.parse::<u32>().is_ok() && !std::path::Path::new(&format!("/proc/{pid}")).exists() {
                        let _ = std::fs::remove_dir_all(e.path());
                    }
                }
            }
        }
        let root = std::env::temp_dir().join(format!("latent0-sliced-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let dir = root.join("registry");
        let store = Store::open(&dir).unwrap();
        let sk = registry::load_or_create_signing_key(&dir.join("coordinator-signing.key")).unwrap();
        registry::register(&store, latent0::model::DEFAULT_MODEL_ID, true, false, "max:1048576", &sk).unwrap();
        let pk = registry::hex(store.public_key().unwrap().as_bytes());
        (root, pk)
    })
}

struct Cell {
    endpoint: WorkerEndpoint,
    thread: std::thread::JoinHandle<Result<(), String>>,
}

fn cell(root: &std::path::Path, name: &str, pk: &str, malicious: Option<&str>) -> Cell {
    let identity = NoiseIdentity::generate().unwrap();
    let identity_file = root.join(format!("{name}.identity"));
    identity.save_to(&identity_file).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let config = NodeConfig {
        identity_file,
        party_id: 0,
        threads: 1,
        verified_worker_dir: Some(root.join(format!("worker-{name}"))),
        coordinator_public_key: Some(pk.to_owned()),
        operator: Some(format!("operator-{name}")),
        memory_limit_bytes: Some(1_000_000_000),
        cache_limit_bytes: Some(1_000_000_000),
        gpu: None,
        shared_cache_dir: None,
        malicious: malicious.map(str::to_owned),
    };
    let thread = std::thread::spawn(move || {
        let (socket, _) = listener.accept().map_err(|e| e.to_string())?;
        serve_connection(socket, &PartyPool::new(config).map_err(|e| e.to_string())?).map_err(|e| format!("{e:#}"))
    });
    Cell { endpoint: WorkerEndpoint { url: format!("ws://{address}/worker/{name}"), identity_key: identity.public }, thread }
}

fn config(root: &std::path::Path, endpoints: Vec<WorkerEndpoint>, spares: Vec<WorkerEndpoint>) -> SessionConfig {
    let mut c = SessionConfig::new(2);
    c.verified_workers = true;
    c.registry_dir = Some(root.join("registry"));
    c.cdn_dir = Some(root.join("registry/cdn"));
    c.workers_root = Some(root.join(format!("client-{}", rand::random::<u32>())));
    c.ledger_dir = Some(root.join(format!("ledgers-{}", rand::random::<u32>())));
    c.worker_transport = WorkerTransportMode::WebSocket;
    c.worker_threads = 1;
    c.slices = 3;
    c.worker_endpoints = endpoints;
    c.replacement_endpoints = spares;
    c
}

fn argmax(v: &[f64]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

#[test]
fn three_cells_per_party_hold_only_their_rows_and_match_plaintext() {
    let _g = serial();
    let (root, pk) = registry_root();
    let public = public();
    let cells: Vec<Cell> = (0..6).map(|c| cell(root, &format!("a{c}"), pk, None)).collect();
    let endpoints = cells.iter().map(|c| c.endpoint.clone()).collect();
    let mut session = Session::start_shares_configured(public, config(root, endpoints, Vec::new())).unwrap();
    let ids = public.tokenize("The capital of France is").unwrap();
    let __emb = session.embed(&ids).unwrap();
    let hidden = session.forward_fused(__emb, 0).unwrap();
    let logits = session.lm_head(hidden.last().unwrap()).unwrap();
    let base: Vec<f64> = public.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap().into_iter().map(f64::from).collect();
    let max_err = base.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert_eq!(argmax(&base), argmax(&logits));
    // the protocol's fixed-point error vs plaintext f32 (same bound class as unsliced runs)
    assert!(max_err < 2e-2, "sliced max logit error {max_err}");
    let run = session.finish().unwrap();
    // slicing is exact: the same session unsliced (one cell per party) gives identical logits
    let whole: Vec<Cell> = (0..2).map(|c| cell(root, &format!("u{c}"), pk, None)).collect();
    let mut cfg1 = config(root, whole.iter().map(|c| c.endpoint.clone()).collect(), Vec::new());
    cfg1.slices = 1;
    let mut s1 = Session::start_shares_configured(public, cfg1).unwrap();
    let __emb = s1.embed(&ids).unwrap();
    let h1 = s1.forward_fused(__emb, 0).unwrap();
    let l1 = s1.lm_head(h1.last().unwrap()).unwrap();
    s1.finish().unwrap();
    for c in whole {
        c.thread.join().unwrap().unwrap();
    }
    assert_eq!(l1, logits, "sliced and unsliced logits must be bit-identical");
    eprintln!("sliced == unsliced (bit-identical); max |logit error| vs plaintext f32 = {max_err:.4}");
    let ss = run.secret_sharing.as_ref().unwrap();
    let v = ss.verified.as_ref().unwrap();
    assert_eq!(v.receipts_rejected, 0);
    assert!(v.receipts_verified > 0);
    assert_eq!(v.load_receipts_verified, 6);
    // every cell downloaded only part of the model; the cells of one party cover it all
    let man = Store::open(root.join("registry")).unwrap();
    let digest = man.resolve(&registry::alias(latent0::model::DEFAULT_MODEL_ID, true, false)).unwrap();
    let total = man.load_verified(&digest).unwrap().m.body.shards.len();
    let mut union = std::collections::BTreeSet::new();
    for (k, info) in &v.ready {
        assert!(info.shard_digests.len() < total, "cell {k} holds {} of {total} shards", info.shard_digests.len());
        if *k < 3 {
            union.extend(info.shard_digests.iter().cloned());
        }
    }
    assert_eq!(union.len(), total, "the 3 cells of party 0 together hold the whole piece");
    eprintln!("cells hold {:?} of {total} shards", v.ready.iter().map(|(_, i)| i.shard_digests.len()).collect::<Vec<_>>());
    for c in cells {
        c.thread.join().unwrap().unwrap();
    }
}

#[test]
fn a_cheating_cell_is_pinned_and_replaced_alone() {
    let _g = serial();
    let (root, pk) = registry_root();
    let public = public();
    // party 1, slice 1 (process index 4) tampers with its rows
    let cells: Vec<Cell> = (0..6).map(|c| cell(root, &format!("b{c}"), pk, if c == 4 { Some("tamper") } else { None })).collect();
    let spare = cell(root, "b-spare", pk, None);
    let endpoints = cells.iter().map(|c| c.endpoint.clone()).collect();
    let mut session = Session::start_shares_configured(public, config(root, endpoints, vec![spare.endpoint.clone()])).unwrap();
    let ids = public.tokenize("The capital of France is").unwrap();
    let __emb = session.embed(&ids).unwrap();
    let hidden = session.forward_fused(__emb, 0).unwrap();
    let logits = session.lm_head(hidden.last().unwrap()).unwrap();
    let base: Vec<f64> = public.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap().into_iter().map(f64::from).collect();
    assert_eq!(argmax(&base), argmax(&logits), "the tampering cell must not change the verified output");
    let run = session.finish().unwrap();
    let v = run.secret_sharing.as_ref().unwrap().verified.as_ref().unwrap().clone();
    assert_eq!(v.replacements.len(), 1, "only the cheating cell is replaced: {:?}", v.replacements.iter().map(|r| (&r.reason, r.slot, r.piece)).collect::<Vec<_>>());
    assert_eq!((v.replacements[0].slot, v.replacements[0].piece), (1, 1));
    assert!(v.slice_attributions >= 1);
    for (k, c) in cells.into_iter().enumerate() {
        let r = c.thread.join().unwrap();
        if k != 4 {
            r.unwrap();
        }
    }
    spare.thread.join().unwrap().unwrap();
}
