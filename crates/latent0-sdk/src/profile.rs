//! The local profile (`$XDG_CONFIG_HOME/latent0/account.json`, mode 0600) and token resolution.
//!
//! Tokens are scoped: a login (user) token can do everything; API tokens can carry
//! `inference`, `contribute` or both. Per-run overrides never change the saved profile:
//! `--token`, `LATENT0_API_TOKEN` (inference) and `LATENT0_CONTRIBUTE_TOKEN` (contribution).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use zeroize::Zeroize;

pub const DEFAULT_API_URL: &str = "https://api.latent0.com";
pub const DEFAULT_COORDINATOR_URL: &str = "https://coord.latent0.com";
pub const DEFAULT_COORDINATOR_PUBKEY: &str = "6418db985f1a33b32e8c641f986b22063df1e20f337148dbaf55b0b8a557b934";

/// Compatible with the profile written by earlier CLI versions (`latent0 auth signup`).
#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Profile {
    pub api_url: String,
    #[serde(default)]
    pub user_id: String,
    #[serde(default)]
    pub user_token: String,
    #[serde(default)]
    pub contributor_tokens: Vec<String>,
    #[serde(default)]
    pub api_tokens: Vec<String>,
    #[serde(default)]
    pub client_key: String,
    /// coordinator (relay) origin; default `$LATENT0_COORDINATOR_URL`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator_url: Option<String>,
}

impl std::fmt::Debug for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Profile").field("api_url", &self.api_url).field("user_id", &self.user_id).finish_non_exhaustive()
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        self.user_token.zeroize();
        self.client_key.zeroize();
        for t in self.contributor_tokens.iter_mut().chain(self.api_tokens.iter_mut()) {
            t.zeroize();
        }
    }
}

pub fn config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("latent0")
}

pub fn profile_path() -> PathBuf {
    config_dir().join("account.json")
}

impl Profile {
    pub fn load() -> Result<Option<Self>> {
        let p = profile_path();
        match std::fs::read_to_string(&p) {
            Ok(s) => Ok(Some(serde_json::from_str(&s).with_context(|| format!("parse {}", p.display()))?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("read {}", p.display())),
        }
    }

    pub fn save(&self) -> Result<()> {
        let p = profile_path();
        let dir = p.parent().context("profile path")?;
        std::fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        }
        let tmp = dir.join(".account.json.tmp");
        {
            use std::io::Write;
            let mut o = std::fs::OpenOptions::new();
            o.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600);
            }
            let mut f = o.open(&tmp)?;
            f.write_all(serde_json::to_string_pretty(self)?.as_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }
}

/// Where and as whom to talk to the network for one command.
#[derive(Clone)]
pub struct Credentials {
    pub api_url: String,
    pub coordinator_url: Option<String>,
    /// for inference (run/chat/serve/balance)
    pub inference_token: Option<String>,
    /// for contribution
    pub contribute_token: Option<String>,
    /// a login token (account management: new tokens)
    pub user_token: Option<String>,
    /// `--token` / `LATENT0_API_TOKEN` given for this command (wins over the profile)
    pub explicit_token: Option<String>,
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Credentials")
            .field("api_url", &self.api_url)
            .field("coordinator_url", &self.coordinator_url)
            .field("inference_token", &self.inference_token.is_some())
            .field("contribute_token", &self.contribute_token.is_some())
            .finish()
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

impl Profile {
    /// Every token this profile holds (login, inference, contribute).
    pub fn all_tokens(&self) -> Vec<String> {
        let mut t: Vec<String> = std::iter::once(&self.user_token).chain(&self.api_tokens).chain(&self.contributor_tokens).filter(|t| !t.is_empty()).cloned().collect();
        t.dedup();
        t
    }

    /// Revoke this profile's tokens on its API (best effort; returns how many were revoked).
    pub fn revoke_on_server(&self) -> Result<u64> {
        let tokens = self.all_tokens();
        if tokens.is_empty() {
            return Ok(0);
        }
        if !self.user_token.is_empty() {
            return crate::Api::new(&self.api_url, &self.user_token)?.revoke_tokens(&tokens);
        }
        // no login token: each token revokes itself
        let mut n = 0;
        for t in &tokens {
            n += crate::Api::new(&self.api_url, t)?.revoke_tokens(std::slice::from_ref(t))?;
        }
        Ok(n)
    }
}

impl Credentials {
    /// Resolve credentials strictly from explicit CLI flags (`--token`, `--api-url`) and
    /// environment variables (`LATENT0_API_TOKEN`, `LATENT0_CONTRIBUTE_TOKEN`,
    /// `LATENT0_API_URL`, `LATENT0_COORDINATOR_URL`). Never reads or saves interactive
    /// CLI login sessions (Section 3).
    pub fn resolve(explicit_token: Option<&str>, explicit_api_url: Option<&str>) -> Result<Self> {
        let api_url = explicit_api_url
            .map(str::to_owned)
            .or_else(|| env("LATENT0_API_URL"))
            .unwrap_or_else(|| DEFAULT_API_URL.to_owned());
        let coordinator_url = env("LATENT0_COORDINATOR_URL");
        let explicit = explicit_token.map(str::to_owned).or_else(|| env("LATENT0_API_TOKEN"));
        let inference_token = explicit.clone();
        let contribute_token = explicit_token
            .map(str::to_owned)
            .or_else(|| env("LATENT0_CONTRIBUTE_KEY"))
            .or_else(|| env("LATENT0_CONTRIBUTE_TOKEN"))
            .or_else(|| env("LATENT0_POOL_CONTRIBUTION_TOKEN"))
            .or_else(|| env("LATENT0_API_TOKEN"));
        let user_token = env("LATENT0_ADMIN_TOKEN").or_else(|| explicit.clone());
        Ok(Self {
            api_url,
            coordinator_url,
            inference_token,
            contribute_token,
            user_token,
            explicit_token: explicit,
        })
    }

    pub fn inference_api(&self) -> Result<crate::Api> {
        let t = self
            .inference_token
            .as_deref()
            .context("set LATENT0_API_TOKEN (or pass --token) to authenticate inference requests")?;
        crate::Api::new(&self.api_url, t)
    }

    /// Account / administrative management (`/v1/me`, tokens, pools): uses `LATENT0_API_TOKEN`,
    /// `LATENT0_ADMIN_TOKEN`, or `--token`.
    pub fn account_api(&self) -> Result<crate::Api> {
        let t = self
            .explicit_token
            .as_deref()
            .or(self.user_token.as_deref())
            .or(self.inference_token.as_deref())
            .context("set LATENT0_API_TOKEN (or pass --token) to authenticate account requests")?;
        crate::Api::new(&self.api_url, t)
    }

    pub fn contribute_api(&self) -> Result<crate::Api> {
        let t = self
            .contribute_token
            .as_deref()
            .context("set LATENT0_CONTRIBUTE_TOKEN (or enroll with `latent0 contribute --pool <slug>`)")?;
        crate::Api::new(&self.api_url, t)
    }

    pub fn coordinator(&self) -> Result<String> {
        let c = self
            .coordinator_url
            .clone()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| DEFAULT_COORDINATOR_URL.to_owned());
        // relay bearers (tickets) follow the same rule as API tokens
        crate::api::check_origin(&c)?;
        Ok(c.trim_end_matches('/').to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // env is process-wide: one test exercises the full env-var precedence chain (no stored CLI login sessions)
    #[test]
    fn explicit_token_beats_env_without_stored_login_sessions() {
        let dir = std::env::temp_dir().join(format!("latent0-sdk-profile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe {
            std::env::set_var("XDG_CONFIG_HOME", &dir);
            std::env::remove_var("LATENT0_API_TOKEN");
            std::env::remove_var("LATENT0_CONTRIBUTE_TOKEN");
            std::env::remove_var("LATENT0_ADMIN_TOKEN");
            std::env::remove_var("LATENT0_API_URL");
            std::env::remove_var("LATENT0_COORDINATOR_URL");
        }
        // Without env vars, CLI does NOT implicitly load a saved login session
        let c = Credentials::resolve(None, None).unwrap();
        assert_eq!(c.api_url, DEFAULT_API_URL);
        assert_eq!(c.coordinator().unwrap(), DEFAULT_COORDINATOR_URL);
        assert!(c.inference_token.is_none());
        assert!(c.contribute_token.is_none());

        unsafe {
            std::env::set_var("LATENT0_API_URL", "http://127.0.0.1:8080");
            std::env::set_var("LATENT0_API_TOKEN", "env-inference");
            std::env::set_var("LATENT0_CONTRIBUTE_TOKEN", "env-contrib");
        }
        let c = Credentials::resolve(None, None).unwrap();
        assert_eq!(c.api_url, "http://127.0.0.1:8080");
        assert_eq!(c.inference_token.as_deref(), Some("env-inference"));
        assert_eq!(c.contribute_token.as_deref(), Some("env-contrib"));

        let c = Credentials::resolve(Some("explicit"), Some("https://x.example")).unwrap();
        assert_eq!(c.inference_token.as_deref(), Some("explicit"));
        assert_eq!(c.contribute_token.as_deref(), Some("explicit"));
        assert_eq!(c.api_url, "https://x.example");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
