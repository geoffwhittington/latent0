//! Coordinator-cluster redirect rules shared by every client of the relay.
//!
//! A clustered coordinator answers a request for a worker it does not own with
//! `307 Temporary Redirect` and a `Location` on the owning instance (see
//! `docs/COORDINATOR_SCALING.md`). Following such a redirect re-sends the cluster bearer
//! token, so the target must be checked first. The rule (`check_redirect`) is:
//!
//! 1. at most [`MAX_COORDINATOR_REDIRECTS`] hops, and never the same URL twice;
//! 2. the scheme class must not change: `ws`/`http` stays plain, `wss`/`https` stays TLS
//!    (no downgrade, and no surprise upgrade that would change the trust anchor);
//! 3. no userinfo in the target;
//! 4. the target host must equal the host of the endpoint the caller was configured with
//!    (any port: that host already receives the token), or the target origin must be in the
//!    caller's own trusted peer list (`LATENT0_COORDINATOR_PEERS`).
//!
//! The peer list comes from the caller's configuration, never from the server's response, so
//! a misbehaving or spoofed redirect cannot widen the set of hosts that see the token.
//! An untrusted redirect is refused; it is not followed without the token either, because
//! the request path (the worker id) is itself metadata.

use tokio_tungstenite::tungstenite::http::Uri;

/// Redirect hops one connect attempt follows.
pub const MAX_COORDINATOR_REDIRECTS: usize = 3;
/// Header a client sets on a followed redirect (hop count), so instances can stop loops.
pub const REDIRECT_HOPS_HEADER: &str = "x-latent0-redirect-hops";
/// Header naming the owning instance on a redirect or misdirected response.
pub const OWNER_HEADER: &str = "x-latent0-owner";
/// Environment variable holding the coordinator instance URLs (comma separated).
pub const PEERS_ENV: &str = "LATENT0_COORDINATOR_PEERS";

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Origin {
    /// `false` = ws/http, `true` = wss/https.
    pub tls: bool,
    pub host: String,
    pub port: u16,
}

fn scheme_tls(scheme: &str) -> Option<bool> {
    match scheme.to_ascii_lowercase().as_str() {
        "ws" | "http" => Some(false),
        "wss" | "https" => Some(true),
        _ => None,
    }
}

/// Parses the origin of an absolute ws/wss/http/https URL.
pub fn origin(url: &str) -> Result<Origin, String> {
    let uri: Uri = url.parse().map_err(|e| format!("invalid URL {url:?}: {e}"))?;
    let tls = uri
        .scheme_str()
        .and_then(scheme_tls)
        .ok_or_else(|| format!("unsupported scheme in {url:?}"))?;
    let authority = uri
        .authority()
        .ok_or_else(|| format!("URL {url:?} has no host"))?;
    if authority.as_str().contains('@') {
        return Err(format!("URL {url:?} must not carry userinfo"));
    }
    let host = authority.host().to_ascii_lowercase();
    if host.is_empty() {
        return Err(format!("URL {url:?} has no host"));
    }
    let port = authority.port_u16().unwrap_or(if tls { 443 } else { 80 });
    Ok(Origin { tls, host, port })
}

/// Parses a comma-separated peer list (`http://c1:8790,https://c2.example`).
pub fn parse_peer_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|peer| !peer.is_empty())
        .map(|peer| peer.trim_end_matches('/').to_owned())
        .collect()
}

/// The caller-side trusted peers from `LATENT0_COORDINATOR_PEERS` (empty if unset).
pub fn trusted_peers_from_env() -> Vec<String> {
    std::env::var(PEERS_ENV)
        .map(|value| parse_peer_list(&value))
        .unwrap_or_default()
}

/// Resolves `location` against `current` and checks it against the redirect rule above.
/// `configured` is the endpoint the caller was configured with (not the previous hop, so
/// trust never escalates along a chain). Returns the absolute URL to follow, with the
/// scheme of `current`'s class (`ws`/`wss` stay WebSocket schemes).
pub fn check_redirect(
    configured: &str,
    current: &str,
    location: &str,
    trusted_peers: &[String],
) -> Result<String, String> {
    let configured_origin = origin(configured)?;
    let current_uri: Uri = current
        .parse()
        .map_err(|e| format!("invalid URL {current:?}: {e}"))?;
    let websocket = matches!(
        current_uri.scheme_str().map(str::to_ascii_lowercase).as_deref(),
        Some("ws" | "wss")
    );
    let absolute = if location.starts_with('/') && !location.starts_with("//") {
        format!(
            "{}://{}{}",
            current_uri.scheme_str().unwrap_or("ws"),
            current_uri.authority().map(|a| a.as_str()).unwrap_or_default(),
            location
        )
    } else {
        location.to_owned()
    };
    let target = origin(&absolute)?;
    if target.tls != configured_origin.tls {
        return Err(format!(
            "refusing redirect to {absolute}: scheme class changes ({} -> {})",
            if configured_origin.tls { "tls" } else { "plain" },
            if target.tls { "tls" } else { "plain" }
        ));
    }
    let same_host = target.host == configured_origin.host;
    let listed = trusted_peers
        .iter()
        .filter_map(|peer| origin(peer).ok())
        .any(|peer| peer == target);
    if !same_host && !listed {
        return Err(format!(
            "refusing redirect to {absolute}: not the configured coordinator host and not in {PEERS_ENV}"
        ));
    }
    // Keep the WebSocket scheme for WebSocket connects (instances advertise http(s) URLs).
    let uri: Uri = absolute
        .parse()
        .map_err(|e| format!("invalid redirect {absolute:?}: {e}"))?;
    let scheme = match (websocket, target.tls) {
        (true, false) => "ws",
        (true, true) => "wss",
        (false, false) => "http",
        (false, true) => "https",
    };
    let path = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let authority = uri.authority().map(|a| a.as_str()).unwrap_or_default();
    Ok(format!("{scheme}://{authority}{path}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_host_redirects_keep_websocket_scheme() {
        assert_eq!(
            check_redirect(
                "ws://127.0.0.1:1/v1/workers/a/session",
                "ws://127.0.0.1:1/v1/workers/a/session",
                "http://127.0.0.1:2/v1/workers/a/session",
                &[]
            )
            .unwrap(),
            "ws://127.0.0.1:2/v1/workers/a/session"
        );
        assert_eq!(
            check_redirect(
                "wss://c.example/v1/workers/a/session",
                "wss://c.example/v1/workers/a/session",
                "/v1/workers/a/session?x=1",
                &[]
            )
            .unwrap(),
            "wss://c.example/v1/workers/a/session?x=1"
        );
    }

    #[test]
    fn redirects_never_downgrade_or_leave_the_cluster() {
        // TLS -> plain is refused even on the same host.
        assert!(check_redirect("wss://c.example/x", "wss://c.example/x", "http://c.example/x", &[]).is_err());
        // plain -> TLS is refused too (scheme class is fixed).
        assert!(check_redirect("ws://c.example/x", "ws://c.example/x", "https://c.example/x", &[]).is_err());
        // Another host is refused unless the caller lists it.
        assert!(check_redirect("wss://c1.example/x", "wss://c1.example/x", "https://evil.example/x", &[]).is_err());
        let peers = parse_peer_list("https://c1.example, https://c2.example:8443/");
        assert_eq!(
            check_redirect("wss://c1.example/x", "wss://c1.example/x", "https://c2.example:8443/x", &peers).unwrap(),
            "wss://c2.example:8443/x"
        );
        // A listed host on another port is a different origin.
        assert!(check_redirect("wss://c1.example/x", "wss://c1.example/x", "https://c2.example/x", &peers).is_err());
        // Userinfo and unknown schemes are refused.
        assert!(check_redirect("ws://a/x", "ws://a/x", "http://u:p@a/x", &[]).is_err());
        assert!(check_redirect("ws://a/x", "ws://a/x", "ftp://a/x", &[]).is_err());
        // Protocol-relative locations are absolute URLs with no scheme: refused.
        assert!(check_redirect("ws://a/x", "ws://a/x", "//evil/x", &[]).is_err());
        // Trust is anchored at the configured endpoint, not the previous hop.
        assert!(check_redirect("ws://a/x", "ws://b/x", "http://b:2/x", &[]).is_err());
    }
}
