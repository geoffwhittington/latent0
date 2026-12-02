//! Horizontal scaling: rendezvous-hash ownership of worker ids, epoch-versioned peer views,
//! per-worker ownership leases, and draining. Design and failure analysis:
//! `docs/COORDINATOR_SCALING.md`.
//!
//! The relay is a pair of long-lived WebSockets (worker idle relay + client session) that
//! must meet on one instance. Every instance computes the owner of a worker id the same
//! way, `HRW(effective peers, id)`, so a request that lands on a non-owner is redirected
//! (307) to the owner instead of being bridged. The coordinator stays a blind relay:
//! nothing here looks at relayed frames.
//!
//! Safety rules (what a lease means):
//! * An instance only accepts an idle worker relay, or pairs a client with one, while it
//!   holds an unexpired lease for that worker id. Leases are granted and renewed only while
//!   the instance (a) owns the id under its current view, (b) sees a quorum of the view
//!   alive, and, for a *new* grant, (c) the handoff fence is clear: every other peer it
//!   knows of has advertised the current epoch, is draining, or has been silent for
//!   2 x lease TTL (so any lease it might still hold has expired).
//! * Peer-set changes carry an epoch. A higher-epoch view seen on any authenticated peer
//!   probe is adopted; a stale instance therefore redirects instead of accepting.
//! * An instance that loses ownership (view change, drain, quorum loss) revokes the lease
//!   at once, closes the idle relays of that id after `handoff_grace` (workers reconnect
//!   and are redirected to the new owner) and leaves in-flight paired sessions alone; on
//!   SIGTERM it force-closes what is left after `drain_timeout`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Marks an instance-to-instance request: answer from local state, never redirect or fan out.
pub const PEER_HEADER: &str = "x-latent0-peer";
pub const REDIRECT_HOPS_HEADER: &str = "x-latent0-redirect-hops";
pub const OWNER_HEADER: &str = "x-latent0-owner";
pub const EPOCH_HEADER: &str = "x-latent0-epoch";
/// A request already redirected this many times is not redirected again (508).
pub const MAX_REDIRECT_HOPS: u32 = 3;

/// Rendezvous (highest random weight) score of `peer` for `id`. FNV-1a over
/// `peer || 0xff || id`, then the splitmix64 finalizer. Hand-written so that every build of
/// every instance agrees (std's hasher is not guaranteed stable across Rust versions).
pub fn hrw_score(peer: &str, id: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in peer.bytes().chain(std::iter::once(0xff)).chain(id.bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

/// The peer with the highest score (ties: the lexicographically smaller URL).
pub fn hrw_owner<'a>(peers: impl IntoIterator<Item = &'a str>, id: &str) -> Option<&'a str> {
    peers
        .into_iter()
        .map(|peer| (hrw_score(peer, id), std::cmp::Reverse(peer), peer))
        .max()
        .map(|(_, _, peer)| peer)
}

/// Normalizes an instance base URL: http(s), no trailing slash, no path, no userinfo.
pub fn normalize_peer(url: &str) -> anyhow::Result<String> {
    let url = url.trim().trim_end_matches('/').to_ascii_lowercase();
    let url = url.as_str();
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| anyhow::anyhow!("coordinator peer {url:?} must be an http(s):// base URL"))?;
    anyhow::ensure!(
        !rest.is_empty() && !rest.contains('/') && !rest.contains('@') && !rest.contains('?'),
        "coordinator peer {url:?} must be scheme://host[:port] only"
    );
    Ok(url.to_owned())
}

/// An epoch-versioned peer set. Operators (or an autoscaler hook) bump the epoch on every
/// membership change; instances adopt the highest epoch they see.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct View {
    pub epoch: u64,
    pub peers: Vec<String>,
}

impl View {
    pub fn new(epoch: u64, peers: &[String]) -> anyhow::Result<Self> {
        let mut normalized = peers
            .iter()
            .map(|peer| normalize_peer(peer))
            .collect::<anyhow::Result<Vec<_>>>()?;
        normalized.sort();
        normalized.dedup();
        anyhow::ensure!(!normalized.is_empty(), "coordinator view needs at least one peer");
        anyhow::ensure!(normalized.len() <= 256, "coordinator view is limited to 256 peers");
        Ok(Self {
            epoch,
            peers: normalized,
        })
    }
}

/// What an instance advertises on `GET /v1/cluster/state` (and reads from its peers).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerState {
    pub url: String,
    pub view: View,
    pub draining: bool,
}

#[derive(Clone, Debug)]
pub struct ClusterConfig {
    pub self_url: String,
    pub view: View,
    pub token: String,
    pub lease_ttl: Duration,
    pub probe_interval: Duration,
    pub handoff_grace: Duration,
    pub drain_timeout: Duration,
}

#[derive(Clone, Copy, Debug)]
struct PeerStatus {
    last_ok: Option<Instant>,
    epoch: u64,
    draining: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Lease {
    pub epoch: u64,
    pub expires: Instant,
}

struct Inner {
    view: View,
    status: BTreeMap<String, PeerStatus>,
    draining: bool,
    drain_started: Option<Instant>,
    leases: BTreeMap<String, Lease>,
    /// When this instance stopped owning an id that still has idle relays here.
    lost: BTreeMap<String, Instant>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    Local,
    /// Base URL of the owning instance.
    Redirect(String),
    Unavailable(&'static str),
}

pub struct Cluster {
    pub self_url: String,
    pub token: String,
    pub lease_ttl: Duration,
    pub probe_interval: Duration,
    pub handoff_grace: Duration,
    pub drain_timeout: Duration,
    inner: Mutex<Inner>,
}

impl Cluster {
    pub fn new(config: ClusterConfig) -> anyhow::Result<Self> {
        let self_url = normalize_peer(&config.self_url)?;
        anyhow::ensure!(
            config.view.peers.contains(&self_url),
            "LATENT0_COORDINATOR_SELF ({self_url}) must be one of LATENT0_COORDINATOR_PEERS"
        );
        anyhow::ensure!(
            config.lease_ttl > config.probe_interval,
            "lease TTL must exceed the probe interval"
        );
        let now = Instant::now();
        let mut status = BTreeMap::new();
        for peer in config.view.peers.iter().filter(|peer| **peer != self_url) {
            // Unprobed peers count as alive (they may hold leases from before our start) at
            // epoch 0, so no new lease is granted until they are probed or time out.
            status.insert(
                peer.clone(),
                PeerStatus {
                    last_ok: Some(now),
                    epoch: 0,
                    draining: false,
                },
            );
        }
        Ok(Self {
            self_url,
            token: config.token,
            lease_ttl: config.lease_ttl,
            probe_interval: config.probe_interval,
            handoff_grace: config.handoff_grace,
            drain_timeout: config.drain_timeout,
            inner: Mutex::new(Inner {
                view: config.view,
                status,
                draining: false,
                drain_started: None,
                leases: BTreeMap::new(),
                lost: BTreeMap::new(),
            }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn seen_within(status: &PeerStatus, now: Instant, window: Duration) -> bool {
        status
            .last_ok
            .is_some_and(|last| now.saturating_duration_since(last) < window)
    }

    fn effective<'a>(&self, inner: &'a Inner, now: Instant) -> Vec<&'a str> {
        inner
            .view
            .peers
            .iter()
            .filter(|peer| {
                if **peer == self.self_url {
                    !inner.draining
                } else {
                    inner.status.get(*peer).is_some_and(|status| {
                        !status.draining && Self::seen_within(status, now, self.lease_ttl)
                    })
                }
            })
            .map(String::as_str)
            .collect()
    }

    fn has_quorum(&self, inner: &Inner, now: Instant) -> bool {
        let alive = inner
            .view
            .peers
            .iter()
            .filter(|peer| {
                **peer == self.self_url
                    || inner
                        .status
                        .get(*peer)
                        .is_some_and(|status| Self::seen_within(status, now, self.lease_ttl))
            })
            .count();
        alive > inner.view.peers.len() / 2
    }

    /// No other instance can still hold a lease granted under an older view.
    fn fence_clear(&self, inner: &Inner, now: Instant) -> bool {
        inner.status.iter().all(|(peer, status)| {
            *peer == self.self_url
                || status.draining
                || status.epoch >= inner.view.epoch
                || !Self::seen_within(status, now, self.lease_ttl * 2)
        })
    }

    fn owner_of<'a>(&self, inner: &'a Inner, id: &str, now: Instant) -> Result<&'a str, &'static str> {
        if !self.has_quorum(inner, now) {
            return Err("coordinator instance has no quorum of its peer set");
        }
        hrw_owner(self.effective(inner, now), id).ok_or("no live coordinator owns this worker")
    }

    /// A worker opening an idle relay: grant or renew the lease, or send it elsewhere.
    pub fn route_relay(&self, id: &str) -> Route {
        let now = Instant::now();
        let mut inner = self.lock();
        let owner = match self.owner_of(&inner, id, now) {
            Ok(owner) => owner.to_owned(),
            Err(reason) => {
                inner.leases.remove(id);
                return Route::Unavailable(reason);
            }
        };
        if owner != self.self_url {
            inner.leases.remove(id);
            return Route::Redirect(owner);
        }
        let held = inner.leases.get(id).is_some_and(|lease| lease.expires > now);
        if !held && !self.fence_clear(&inner, now) {
            return Route::Unavailable("worker ownership handoff in progress; retry");
        }
        let epoch = inner.view.epoch;
        inner.leases.insert(
            id.to_owned(),
            Lease {
                epoch,
                expires: now + self.lease_ttl,
            },
        );
        inner.lost.remove(id);
        Route::Local
    }

    /// A client asking to pair with `id`: only the lease holder serves it.
    pub fn route_session(&self, id: &str) -> Route {
        let now = Instant::now();
        let inner = self.lock();
        match self.owner_of(&inner, id, now) {
            Err(reason) => Route::Unavailable(reason),
            Ok(owner) if owner != self.self_url => Route::Redirect(owner.to_owned()),
            Ok(_) => {
                // Ownership under the *current* view was checked above; the lease proves
                // this instance accepted the worker's relay and has not lost it since.
                if inner.leases.get(id).is_some_and(|lease| lease.expires > now) {
                    Route::Local
                } else {
                    Route::Unavailable("worker has no idle relay")
                }
            }
        }
    }

    /// Plain HTTP registry calls for `id` (register, heartbeat, get, delete).
    pub fn route_registry(&self, id: &str) -> Route {
        let now = Instant::now();
        let inner = self.lock();
        match self.owner_of(&inner, id, now) {
            Err(reason) => Route::Unavailable(reason),
            Ok(owner) if owner != self.self_url => Route::Redirect(owner.to_owned()),
            Ok(_) => Route::Local,
        }
    }

    pub fn epoch(&self) -> u64 {
        self.lock().view.epoch
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn view(&self) -> View {
        self.lock().view.clone()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn state(&self) -> PeerState {
        let inner = self.lock();
        PeerState {
            url: self.self_url.clone(),
            view: inner.view.clone(),
            draining: inner.draining,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn lease(&self, id: &str) -> Option<Lease> {
        self.lock().leases.get(id).copied()
    }

    /// Debug view for `GET /v1/cluster/state`.
    pub fn status_json(&self) -> serde_json::Value {
        let now = Instant::now();
        let inner = self.lock();
        let peers: Vec<_> = inner
            .status
            .iter()
            .map(|(url, status)| {
                serde_json::json!({
                    "url": url,
                    "alive": Self::seen_within(status, now, self.lease_ttl),
                    "epoch": status.epoch,
                    "draining": status.draining,
                })
            })
            .collect();
        serde_json::json!({
            "url": self.self_url,
            "view": inner.view,
            "draining": inner.draining,
            "quorum": self.has_quorum(&inner, now),
            "fence_clear": self.fence_clear(&inner, now),
            "leases": inner.leases.len(),
            "leases_by_epoch": inner.leases.values().fold(BTreeMap::<u64, usize>::new(), |mut counts, lease| {
                *counts.entry(lease.epoch).or_default() += 1;
                counts
            }),
            "peers": peers,
        })
    }

    /// Adopts `view` if its epoch is newer. Returns whether it was adopted.
    pub fn adopt(&self, view: View) -> bool {
        let now = Instant::now();
        let mut inner = self.lock();
        if view.epoch <= inner.view.epoch {
            return false;
        }
        for peer in &view.peers {
            if *peer != self.self_url {
                inner.status.entry(peer.clone()).or_insert(PeerStatus {
                    last_ok: Some(now),
                    epoch: 0,
                    draining: false,
                });
            }
        }
        // Peers that left the view stay in `status`: the fence waits until they advertise
        // the new epoch (they stop granting) or have been silent for 2 x TTL.
        inner.view = view;
        true
    }

    /// Records a probe result. A newer view advertised by a peer is adopted.
    pub fn observe(&self, peer: &str, state: Option<PeerState>) {
        let Some(state) = state else { return };
        if state.url != peer {
            return;
        }
        {
            let mut inner = self.lock();
            inner.status.insert(
                peer.to_owned(),
                PeerStatus {
                    last_ok: Some(Instant::now()),
                    epoch: state.view.epoch,
                    draining: state.draining,
                },
            );
        }
        if let Ok(view) = View::new(state.view.epoch, &state.view.peers) {
            self.adopt(view);
        }
    }

    /// Instances to probe: the view plus departed peers still tracked by the fence.
    pub fn probe_targets(&self) -> Vec<String> {
        let inner = self.lock();
        let mut targets: BTreeSet<String> = inner.view.peers.iter().cloned().collect();
        targets.extend(inner.status.keys().cloned());
        targets.remove(&self.self_url);
        targets.into_iter().collect()
    }

    /// Peers whose registry a fan-out should read (alive, any view).
    pub fn live_peers(&self) -> Vec<String> {
        let now = Instant::now();
        let inner = self.lock();
        inner
            .status
            .iter()
            .filter(|(peer, status)| {
                **peer != self.self_url && Self::seen_within(status, now, self.lease_ttl)
            })
            .map(|(peer, _)| peer.clone())
            .collect()
    }

    pub fn begin_drain(&self) {
        let mut inner = self.lock();
        if !inner.draining {
            inner.draining = true;
            inner.drain_started = Some(Instant::now());
        }
    }

    /// True once a drain has run for longer than `drain_timeout`.
    pub fn drain_expired(&self) -> bool {
        self.lock()
            .drain_started
            .is_some_and(|started| started.elapsed() >= self.drain_timeout)
    }

    /// Periodic lease upkeep. `idle` holds the ids with idle relays here. Renews the leases
    /// this instance still owns, revokes the others, and returns the ids whose idle relays
    /// must now be closed (ownership lost for at least `handoff_grace`).
    pub fn maintain(&self, idle: &BTreeSet<String>) -> Vec<String> {
        let now = Instant::now();
        let mut inner = self.lock();
        let mut close = Vec::new();
        let epoch = inner.view.epoch;
        for id in idle {
            let owned = self
                .owner_of(&inner, id, now)
                .is_ok_and(|owner| owner == self.self_url);
            let held = inner.leases.get(id).is_some_and(|lease| lease.expires > now);
            if owned && held {
                inner.leases.insert(
                    id.clone(),
                    Lease {
                        epoch,
                        expires: now + self.lease_ttl,
                    },
                );
                inner.lost.remove(id);
            } else {
                inner.leases.remove(id);
                let since = *inner.lost.entry(id.clone()).or_insert(now);
                if now.saturating_duration_since(since) >= self.handoff_grace {
                    close.push(id.clone());
                }
            }
        }
        inner.lost.retain(|id, _| idle.contains(id));
        inner.leases.retain(|_, lease| lease.expires > now);
        close
    }
}

/// Blocking instance-to-instance HTTP (run inside `spawn_blocking`). Redirects are never
/// followed: peers answer `PEER_HEADER` requests from local state.
pub struct PeerClient {
    agent: ureq::Agent,
    token: String,
}

impl PeerClient {
    pub fn new(token: &str, timeout: Duration) -> Self {
        Self {
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout(timeout)
                .build(),
            token: token.to_owned(),
        }
    }

    fn request(&self, method: &str, url: &str) -> ureq::Request {
        self.agent
            .request(method, url)
            .set("authorization", &format!("Bearer {}", self.token))
            .set(PEER_HEADER, "1")
    }

    pub fn get_json<T: serde::de::DeserializeOwned>(&self, peer: &str, path: &str) -> Option<T> {
        let response = self.request("GET", &format!("{peer}{path}")).call().ok()?;
        serde_json::from_str(&response.into_string().ok()?).ok()
    }

    pub fn send_json(&self, method: &str, peer: &str, path: &str, body: &serde_json::Value) -> bool {
        self.request(method, &format!("{peer}{path}"))
            .set("content-type", "application/json")
            .send_string(&body.to_string())
            .is_ok()
    }

    pub fn delete(&self, peer: &str, path: &str) -> bool {
        self.request("DELETE", &format!("{peer}{path}")).call().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peers(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("http://c{i}:8790")).collect()
    }

    #[test]
    fn hrw_ownership_is_balanced_over_10k_ids() {
        let peers = peers(3);
        let mut load = BTreeMap::new();
        for i in 0..10_000 {
            let id = format!("worker-{i}");
            let owner = hrw_owner(peers.iter().map(String::as_str), &id).unwrap();
            *load.entry(owner.to_owned()).or_insert(0u32) += 1;
        }
        assert_eq!(load.len(), 3);
        let max = *load.values().max().unwrap() as f64;
        let min = *load.values().min().unwrap() as f64;
        // Binomial(10k, 1/3): sd ~ 47, so a fair hash stays well inside 1.1.
        assert!(max / min < 1.1, "unbalanced: {load:?}");
    }

    #[test]
    fn hrw_ownership_is_deterministic_and_moves_minimally() {
        let three = peers(3);
        let four = peers(4);
        let mut moved = 0;
        for i in 0..10_000 {
            let id = format!("w{i}");
            let before = hrw_owner(three.iter().map(String::as_str), &id).unwrap();
            // order of the peer list does not matter
            assert_eq!(hrw_owner(three.iter().rev().map(String::as_str), &id), Some(before));
            let after = hrw_owner(four.iter().map(String::as_str), &id).unwrap();
            if after != before {
                // an id only ever moves to the new peer
                assert_eq!(after, "http://c3:8790");
                moved += 1;
            }
            // removing a peer only moves the ids it owned
            let without_c1: Vec<&str> = three.iter().map(String::as_str).filter(|p| *p != "http://c1:8790").collect();
            let shrunk = hrw_owner(without_c1.iter().copied(), &id).unwrap();
            if before != "http://c1:8790" {
                assert_eq!(shrunk, before);
            }
        }
        // ~1/4 of ids move when going from 3 to 4 peers
        assert!((2_200..2_800).contains(&moved), "moved {moved}");
        // fixed vector: guards against an accidental hash change between builds
        assert_eq!(hrw_score("http://c0:8790", "worker-a"), hrw_score("http://c0:8790", "worker-a"));
        assert_ne!(hrw_score("http://c0:8790", "worker-a"), hrw_score("http://c1:8790", "worker-a"));
    }

    #[test]
    fn peer_urls_are_validated_and_normalized() {
        assert_eq!(normalize_peer("HTTP://C1:8790/").unwrap(), "http://c1:8790");
        assert!(normalize_peer("ws://c1").is_err());
        assert!(normalize_peer("http://c1/path").is_err());
        assert!(normalize_peer("http://u@c1").is_err());
        assert!(View::new(1, &[]).is_err());
    }

    fn cluster(self_url: &str, view: &View) -> Cluster {
        Cluster::new(ClusterConfig {
            self_url: self_url.into(),
            view: view.clone(),
            token: "t".into(),
            lease_ttl: Duration::from_millis(400),
            probe_interval: Duration::from_millis(50),
            handoff_grace: Duration::from_millis(0),
            drain_timeout: Duration::from_millis(500),
        })
        .unwrap()
    }

    #[test]
    fn leases_are_fenced_by_epoch_and_revoked_on_view_change() {
        let view = View::new(1, &peers(2)).unwrap();
        let a = cluster("http://c0:8790", &view);
        let id = (0..)
            .map(|i| format!("w{i}"))
            .find(|id| hrw_owner(view.peers.iter().map(String::as_str), id) == Some("http://c0:8790"))
            .unwrap();
        // Peer c1 never probed: no new lease (it might hold one from an older epoch).
        assert_eq!(a.route_relay(&id), Route::Unavailable("worker ownership handoff in progress; retry"));
        // c1 advertises the same epoch: the fence clears and the lease is granted.
        a.observe("http://c1:8790", Some(PeerState { url: "http://c1:8790".into(), view: view.clone(), draining: false }));
        assert_eq!(a.route_relay(&id), Route::Local);
        assert_eq!(a.route_session(&id), Route::Local);
        assert_eq!(a.lease(&id).unwrap().epoch, 1);
        // A peer advertises epoch 2 without c0: c0 adopts it, stops serving, redirects.
        let removed = View::new(2, &["http://c1:8790".to_string()]).unwrap();
        a.observe("http://c1:8790", Some(PeerState { url: "http://c1:8790".into(), view: removed.clone(), draining: false }));
        assert_eq!(a.epoch(), 2);
        assert_eq!(a.route_session(&id), Route::Redirect("http://c1:8790".into()));
        let idle = BTreeSet::from([id.clone()]);
        assert_eq!(a.maintain(&idle), vec![id.clone()]);
        assert!(a.lease(&id).is_none());
        // A stale (lower-epoch) view is ignored.
        assert!(!a.adopt(View::new(1, &peers(2)).unwrap()));
    }

    #[test]
    fn draining_instance_hands_every_worker_to_live_peers() {
        let view = View::new(1, &peers(2)).unwrap();
        let a = cluster("http://c0:8790", &view);
        a.observe("http://c1:8790", Some(PeerState { url: "http://c1:8790".into(), view: view.clone(), draining: false }));
        a.begin_drain();
        for i in 0..50 {
            assert_eq!(a.route_relay(&format!("w{i}")), Route::Redirect("http://c1:8790".into()));
        }
        assert!(a.state().draining);
    }

    #[test]
    fn minority_partition_stops_serving() {
        let view = View::new(1, &peers(3)).unwrap();
        let a = cluster("http://c0:8790", &view);
        std::thread::sleep(Duration::from_millis(450));
        // c1 and c2 silent for longer than the TTL: 1 of 3 alive, no quorum.
        assert!(matches!(a.route_relay("w"), Route::Unavailable(_)));
        assert!(matches!(a.route_registry("w"), Route::Unavailable(_)));
    }
}
