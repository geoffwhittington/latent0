//! Model sharding (workers hold only a piece of the model, assigned at run time and
//! re-assignable) and encrypted client <-> worker links.

use latent0_engine::full::{Session, compare};
use std::sync::OnceLock;
use std::time::Duration;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) });
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

fn set(k: &str, v: Option<&str>) {
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

const PROMPT: &str = "The capital of Finland is";

/// Prefill + 1 generated token over secret-sharing parties; optional re-assignment of
/// the pieces between the two forward passes. Returns (logits, stats).
fn run_ss(shards: usize, reassign: Option<Vec<(usize, usize)>>) -> (Vec<Vec<f64>>, latent0_engine::full::RunStats) {
    let p = public();
    set("LATENT0_SHARDS", Some(&shards.to_string()));
    let ids = p.tokenize(PROMPT).unwrap();
    let mut s = Session::start_shares_full(p, 3, Some(1), false, true, Duration::ZERO, &[], 0).unwrap();
    let e = s.embed(&ids).unwrap();
    let h = s.forward_fused(e, 0).unwrap();
    let l1 = s.lm_head(h.last().unwrap()).unwrap();
    if let Some(r) = reassign {
        s.load_pieces(&r).unwrap();
    }
    let next = latent0_engine::full::argmax(&l1);
    let e2 = s.embed(&[next]).unwrap();
    let h2 = s.forward_fused(e2, ids.len()).unwrap();
    let l2 = s.lm_head(h2.last().unwrap()).unwrap();
    set("LATENT0_SHARDS", None);
    (vec![l1, l2], s.finish().unwrap())
}

/// Parse a party transcript (decrypted stream it received): LOADs and requested layers.
fn parse_transcript(t: &[u8]) -> (Vec<(usize, usize)>, Vec<usize>) {
    let u32_at = |p: usize| u32::from_le_bytes(t[p..p + 4].try_into().unwrap());
    let (mut pos, mut loads, mut layers) = (0usize, Vec::new(), Vec::new());
    while pos + 4 <= t.len() {
        let layer = u32_at(pos);
        pos += 4;
        if layer == u32::MAX {
            break;
        }
        if layer == latent0_engine::ss::LOAD_CMD {
            let len = u32_at(pos) as usize;
            pos += 4 + len;
            loads.push((u32_at(pos) as usize, u32_at(pos + 4) as usize));
            pos += 12;
            continue;
        }
        if layer == latent0_engine::ss::FETCH_CMD {
            pos += 8;
            continue;
        }
        let nvec = u32_at(pos + 8) as usize;
        pos += 12;
        for _ in 0..nvec {
            let kind = t[pos];
            pos += 1;
            match kind {
                0 => pos += 4 + 8 * u32_at(pos) as usize,
                2 => pos += 4 + (61 * u32_at(pos) as usize).div_ceil(8),
                _ => pos += 36,
            }
        }
        // reply mode (+ λ, k, c for compact replies)
        let mode = t[pos];
        pos += 1 + if mode == latent0_engine::ss::REPLY_COMPACT { 10 } else { 0 };
        // verified-mode extension (attempt id + nonce)
        let ext = t[pos];
        pos += 1 + if ext == 1 { 24 } else { 0 };
        layers.push(layer as usize);
    }
    (loads, layers)
}

#[test]
fn sharded_parties_are_exact_and_hold_only_their_piece() {
    let _g = serial();
    init();
    let (base, st1) = run_ss(1, None);
    let dir = std::env::temp_dir().join(format!("l0shard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    set("LATENT0_SS_TRANSCRIPT_DIR", Some(dir.to_str().unwrap()));
    let (sh, st3) = run_ss(3, None);
    set("LATENT0_SS_TRANSCRIPT_DIR", None);
    // field arithmetic is exact: splitting the model changes nothing in the output
    assert_eq!(base, sh, "sharded logits differ from unsharded");
    let p = public();
    let ids = p.tokenize(PROMPT).unwrap();
    let bl = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    assert!(compare(p, &bl, &sh[0], ids.len() - 1).top1_match);
    let ss3 = st3.secret_sharing.unwrap();
    let ss1 = st1.secret_sharing.unwrap();
    assert_eq!(ss3.shards, 3);
    assert_eq!(ss3.worker_rss_bytes.len(), 9);
    let max3 = *ss3.worker_rss_bytes.iter().max().unwrap();
    let min1 = *ss1.worker_rss_bytes.iter().min().unwrap();
    assert!(max3 * 10 < min1 * 7, "a 1/3 piece should need well under the whole model's memory ({max3} vs {min1})");
    assert!(ss3.links_encrypted);
    // every worker process received requests ONLY for the layers of its piece
    let nl = p.transformer.cfg.num_hidden_layers;
    let ranges = ss3.shard_ranges.clone();
    for party in 0..3 {
        for (k, &(a, e)) in ranges.iter().enumerate() {
            let t = std::fs::read(dir.join(format!("party-{party}-s{k}.bin"))).unwrap();
            let (loads, layers) = parse_transcript(&t);
            assert_eq!(loads, vec![(a, e)]);
            assert!(!layers.is_empty(), "piece {k} unused");
            assert!(layers.iter().all(|l| (a..e).contains(l)), "party {party} piece {k} ({a}..{e}) got layers {layers:?}");
            if k + 1 == ranges.len() {
                assert!(layers.contains(&nl), "LM head round must go to the last piece");
            }
        }
    }
}

#[test]
fn pieces_can_be_reassigned_mid_session() {
    let _g = serial();
    init();
    let nl = public().transformer.cfg.num_hidden_layers;
    let (base, _) = run_ss(1, None);
    let (moved, st) = run_ss(2, Some(vec![(0, 4), (4, nl + 1)]));
    assert_eq!(base, moved, "re-assigning pieces changed the output");
    let ss = st.secret_sharing.unwrap();
    assert_eq!(ss.loads, 2);
    assert_eq!(ss.shard_ranges, vec![(0, 4), (4, nl + 1)]);
    // the small piece now uses much less memory than the big one
    assert!(ss.worker_rss_bytes[0] < ss.worker_rss_bytes[1], "{:?}", ss.worker_rss_bytes);
}

/// A network eavesdropper on every link sees only AEAD ciphertext; with link encryption
/// disabled (positive control) the very same bytes the party received are on the wire.
#[test]
fn links_hide_shares_from_eavesdropper() {
    let _g = serial();
    init();
    let p = public();
    let ids = p.tokenize(PROMPT).unwrap();
    for plain in [false, true] {
        let dir = std::env::temp_dir().join(format!("l0wire-{}-{plain}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        set("LATENT0_SS_TRANSCRIPT_DIR", Some(dir.to_str().unwrap()));
        set("LATENT0_SS_WIRE_DIR", Some(dir.to_str().unwrap()));
        set("LATENT0_SS_PLAIN_LINKS", if plain { Some("1") } else { None });
        // full shares so that every party receives large share vectors
        set("LATENT0_SS_FULL_SHARES", Some("1"));
        let mut s = Session::start_shares_full(p, 3, None, false, true, Duration::ZERO, &[], 0).unwrap();
        let e = s.embed(&ids).unwrap();
        let h = s.forward_fused(e, 0).unwrap();
        let _ = s.lm_head(h.last().unwrap()).unwrap();
        let st = s.finish().unwrap();
        for k in ["LATENT0_SS_TRANSCRIPT_DIR", "LATENT0_SS_WIRE_DIR", "LATENT0_SS_PLAIN_LINKS", "LATENT0_SS_FULL_SHARES"] {
            set(k, None);
        }
        assert_eq!(st.secret_sharing.as_ref().unwrap().links_encrypted, !plain);
        for party in 0..3 {
            let t = std::fs::read(dir.join(format!("party-{party}.bin"))).unwrap();
            let w = std::fs::read(dir.join(format!("party-{party}.wire"))).unwrap();
            assert!(t.len() > 1_000_000, "transcript too small");
            // 32-byte windows of what the party decrypted, searched for on the wire
            let mut found = 0;
            let probes = 64;
            for j in 0..probes {
                let off = 1000 + j * (t.len() - 2000) / probes;
                let win = &t[off..off + 32];
                if w.windows(32).any(|x| x == win) {
                    found += 1;
                }
            }
            if plain {
                assert_eq!(found, probes, "positive control: plaintext link must expose the share bytes");
            } else {
                assert_eq!(found, 0, "party {party}: share bytes visible on an encrypted link");
                // overhead: 4-byte length + 16-byte tag per ≤64 KB frame, plus the handshake
                assert!(w.len() < t.len() + t.len() / 1000 + 4096, "wire {} vs plaintext {}", w.len(), t.len());
            }
        }
    }
}

/// The E2E-encrypted tier with the model split over two CKKS servers: each server holds
/// only its piece (and no secret key); outputs still match plaintext.
#[cfg(feature = "ckks")]
#[test]
fn ckks_servers_hold_pieces_and_stay_exact() {
    let _g = serial();
    init();
    let p = public();
    set("LATENT0_SHARDS", Some("2"));
    let ids = p.tokenize("Paris is in").unwrap();
    let mut seed = [7u8; 32];
    seed[0] = 1;
    let mut s = Session::start(p, seed).unwrap();
    set("LATENT0_SHARDS", None);
    let e = s.embed(&ids).unwrap();
    let h = s.forward(e, 0).unwrap();
    let lg = s.lm_head(h.last().unwrap()).unwrap();
    let bl = p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap();
    let c = compare(p, &bl, &lg, ids.len() - 1);
    assert!(c.top1_match && c.max_abs_logit_err < 1e-2, "{c:?}");
    let st = s.finish().unwrap();
    assert_eq!(st.shard_ranges.len(), 2);
    assert_eq!(st.shard_rss_bytes.len(), 2);
}
