//! Worker versions: which contributor builds may serve sessions.
//!
//! Workers advertise `version:<semver>` and `protocol:<name>` capabilities (the `latent0`
//! release and the secret-sharing wire protocol). The API keeps both on the worker record and
//! enforces a policy:
//! * `LATENT0_MIN_WORKER_VERSION` (default `0.0.0`): older workers are refused at registration
//!   (426) and marked `outdated` (never scheduled: scheduling only picks online/available).
//! * `LATENT0_WORKER_PROTOCOLS` (default `latent0-ss/3`, comma-separated): a worker speaking
//!   another protocol is refused the same way. A worker that advertises no protocol (a legacy
//!   build) is accepted only while the minimum version is `0.0.0`.
//! * `LATENT0_LATEST_WORKER_VERSION` (default: this API's version): returned in heartbeats so
//!   contributors can tell their users that an upgrade exists.
//!
//! The policy is re-applied to every known worker at startup, so raising the minimum takes
//! effect without waiting for heartbeats.

pub type Version = (u64, u64, u64);

pub fn parse(v: &str) -> Option<Version> {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut it = core.split('.').map(|p| p.parse::<u64>().ok());
    let v = (it.next()??, it.next().unwrap_or(Some(0))?, it.next().unwrap_or(Some(0))?);
    if it.next().is_some() {
        return None;
    }
    Some(v)
}

pub fn show(v: Version) -> String {
    format!("{}.{}.{}", v.0, v.1, v.2)
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub min: Version,
    pub protocols: Vec<String>,
    pub latest: String,
}

impl Policy {
    pub fn from_env() -> Self {
        let min = std::env::var("LATENT0_MIN_WORKER_VERSION").ok().and_then(|v| parse(&v)).unwrap_or((0, 0, 0));
        let protocols = std::env::var("LATENT0_WORKER_PROTOCOLS")
            .ok()
            .map(|v| v.split(',').map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).collect::<Vec<_>>())
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| vec!["latent0-ss/3".to_owned()]);
        let latest = std::env::var("LATENT0_LATEST_WORKER_VERSION").ok().filter(|v| parse(v).is_some()).unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned());
        Self { min, protocols, latest }
    }

    /// `Err(reason)` when a worker with this version/protocol may not serve.
    pub fn check(&self, version: &str, protocol: &str) -> Result<(), String> {
        let v = if version.is_empty() { Some((0, 0, 0)) } else { parse(version) };
        let Some(v) = v else { return Err(format!("unreadable worker version {version:?}")) };
        if v < self.min {
            return Err(format!("worker version {} is older than the network minimum {}; upgrade latent0", show(v), show(self.min)));
        }
        if protocol.is_empty() {
            if self.min > (0, 0, 0) {
                return Err("worker does not report its protocol (a legacy build); upgrade latent0".into());
            }
        } else if !self.protocols.iter().any(|p| p == protocol) {
            return Err(format!("worker protocol {protocol} is not supported by this network ({}); upgrade latent0", self.protocols.join(", ")));
        }
        Ok(())
    }
}

/// The `version:` and `protocol:` capability values ("" when absent).
pub fn from_capabilities(caps: &[String]) -> (String, String) {
    let get = |k: &str| caps.iter().find_map(|c| c.strip_prefix(k)).map(|v| v.chars().take(64).collect::<String>()).unwrap_or_default();
    (get("version:"), get("protocol:"))
}

/// Mark every known worker the policy refuses as `outdated` (startup).
pub async fn enforce(db: &sqlx::PgPool, policy: &Policy) -> anyhow::Result<u64> {
    use sqlx::Row;
    let rows = sqlx::query("SELECT id,version,protocol FROM workers WHERE state <> 'outdated'").fetch_all(db).await?;
    let mut n = 0;
    for r in rows {
        if policy.check(&r.get::<String, _>("version"), &r.get::<String, _>("protocol")).is_err() {
            sqlx::query("UPDATE workers SET state='outdated' WHERE id=$1").bind(r.get::<String, _>("id")).execute(db).await?;
            n += 1;
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_parse_and_compare() {
        assert_eq!(parse("0.2.0"), Some((0, 2, 0)));
        assert_eq!(parse("v1.10"), Some((1, 10, 0)));
        assert_eq!(parse("1.2.3-rc.1+abc"), Some((1, 2, 3)));
        assert_eq!(parse("x"), None);
        assert_eq!(parse("1.2.3.4"), None);
        assert!(parse("0.10.0") > parse("0.9.9"));
    }

    #[test]
    fn policy_refuses_old_and_foreign_workers() {
        let p = Policy { min: (0, 2, 0), protocols: vec!["latent0-ss/3".into()], latest: "0.2.1".into() };
        assert!(p.check("0.2.0", "latent0-ss/3").is_ok());
        assert!(p.check("0.1.9", "latent0-ss/3").is_err());
        assert!(p.check("0.3.0", "latent0-ss/2").is_err());
        assert!(p.check("0.3.0", "").is_err(), "legacy builds need min 0.0.0");
        assert!(p.check("", "latent0-ss/3").is_err());
        let open = Policy { min: (0, 0, 0), ..p };
        assert!(open.check("", "").is_ok(), "legacy workers accepted while no minimum is set");
    }
}
