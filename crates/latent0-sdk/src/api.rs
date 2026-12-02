//! Typed client for the Latent0 account API (accounts, scoped tokens, credits, sessions,
//! worker registration). Blocking (ureq); every call carries one bearer token.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

/// The request needs more credits than are available. Nothing was charged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsufficientCredits {
    pub available: i64,
    pub required: i64,
}

impl std::fmt::Display for InsufficientCredits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "insufficient credits: {} available, {} required", self.available, self.required)
    }
}
impl std::error::Error for InsufficientCredits {}

/// Convert a raw HTTP error body (JSON, Cloudflare/nginx HTML 502/503/504 page, or plain text)
/// into a concise, single-line human-readable message so workers and CLI never spam raw HTML.
pub fn summarize_http_error(code: u16, body: &str) -> String {
    let trimmed = body.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if let Some(msg) = v["error"]["message"]
            .as_str()
            .or_else(|| v["error"].as_str())
            .or_else(|| v["message"].as_str())
        {
            return msg.to_owned();
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_html = lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.contains("<head>")
        || lower.contains("</html>");
    if is_html {
        let title = lower.find("<title>").and_then(|start| {
            let rest = &trimmed[start + 7..];
            let end = rest.to_ascii_lowercase().find("</title>")?;
            let t = rest[..end].split_whitespace().collect::<Vec<_>>().join(" ");
            if t.is_empty() { None } else { Some(t) }
        });
        return match code {
            502 | 503 | 504 | 520..=526 => match title {
                Some(t) => format!("{t} (server may be restarting)"),
                None => "upstream temporarily unavailable (server may be restarting)".into(),
            },
            _ => title.unwrap_or_else(|| format!("unexpected HTML error response (HTTP {code})")),
        };
    }
    if trimmed.is_empty() {
        return match code {
            502 => "Bad Gateway (server may be restarting)".into(),
            503 => "Service Unavailable (server may be restarting)".into(),
            504 => "Gateway Timeout".into(),
            _ => format!("HTTP {code}"),
        };
    }
    let compact = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.len() > 200 {
        format!("{}…", &compact[..200])
    } else {
        compact
    }
}

/// An HTTP error from the API (status + message).
#[derive(Debug, Clone)]
pub struct ApiStatus {
    pub status: u16,
    pub message: String,
}
impl std::fmt::Display for ApiStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "API error {}: {}", self.status, self.message)
    }
}
impl std::error::Error for ApiStatus {}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Credits {
    pub balance: i64,
    pub held: i64,
    pub available: i64,
    #[serde(default)]
    pub earned_total: i64,
    #[serde(default)]
    pub spent_total: i64,
    #[serde(default)]
    pub granted_total: i64,
    #[serde(default)]
    pub verified_payouts: i64,
    #[serde(default)]
    pub recent: Vec<Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Quote {
    pub model: String,
    pub reserve: i64,
    pub available: i64,
    pub sufficient: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct WorkerRef {
    pub id: String,
    pub endpoint_url: String,
    pub public_key: String,
    /// a reachable direct address the worker advertises (`direct:ws://host:port`); tried first
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_url: Option<String>,
}

/// A started device-code login: show `user_code` and `verification_uri` to the user.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DeviceLogin {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub verification_uri_complete: String,
    pub expires_in: u64,
    pub interval: u64,
}

/// A reserved session: credits held and a worker quorum assigned for a client on this device.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SessionGrant {
    pub session_id: String,
    /// how long the workers are held without a renewal (older APIs: none)
    #[serde(default)]
    pub worker_lease_s: Option<u64>,
    pub model: String,
    pub reserved: i64,
    pub shares: usize,
    pub threshold: usize,
    pub pieces: usize,
    #[serde(default)]
    pub piece_plan: Option<Vec<(usize, usize)>>,
    /// MB slicing: cells per piece per party (workers are party-major: shares × pieces × slices)
    #[serde(default = "one")]
    pub slices: usize,
    pub workers: Vec<WorkerRef>,
    #[serde(default)]
    pub spares: Vec<WorkerRef>,
    /// worker id -> client relay ticket (absent when the API has no ticket key)
    #[serde(default)]
    pub relay_tickets: Option<HashMap<String, String>>,
}

/// Verified work to pay for, and the tokens to charge.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Settlement {
    /// the verified job id (workers attest their replies under it)
    pub job_id: Option<String>,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub workers: Vec<WorkerUsage>,
    pub outcome: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerUsage {
    pub worker_id: String,
    pub verified_replies: i64,
    /// network round trip this client measured to the worker (timed reply minus the worker's
    /// own compute), ms: the API remembers it for THIS user's future scheduling only
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    /// sustained wire bandwidth observed for this worker during the session (Mbps)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bw_mbps: Option<f64>,
    #[serde(skip)]
    pub timed: (f64, f64, i64),
}

/// Result of a hosted `POST /v1/chat/completions` call (streaming SSE or JSON).
#[derive(Debug, Clone, Default)]
pub struct ChatCompletionResult {
    pub text: String,
    pub model: String,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub latent0: Value,
}

/// Parse one OpenAI SSE `data: ...` payload line into `(delta_text, done, error_msg)` and
/// accumulate metadata into `out`.
pub(crate) fn apply_chat_sse_data(data: &str, out: &mut ChatCompletionResult) -> Result<(Option<String>, bool)> {
    let data = data.trim();
    if data.is_empty() {
        return Ok((None, false));
    }
    if data == "[DONE]" {
        return Ok((None, true));
    }
    let chunk: Value = serde_json::from_str(data).context("parse hosted SSE chunk")?;
    if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
        let msg = err["message"]
            .as_str()
            .or_else(|| err.as_str())
            .unwrap_or("hosted inference failed");
        bail!("{msg}");
    }
    if let Some(m) = chunk["model"].as_str() {
        if !m.is_empty() {
            out.model = m.to_owned();
        }
    }
    if let Some(u) = chunk.get("usage").filter(|v| v.is_object()) {
        out.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(out.prompt_tokens);
        out.completion_tokens = u["completion_tokens"].as_u64().unwrap_or(out.completion_tokens);
    }
    if let Some(l0) = chunk.get("latent0").filter(|v| !v.is_null()) {
        out.latent0 = l0.clone();
    }
    let mut delta_text = None;
    if let Some(choice) = chunk["choices"].as_array().and_then(|a| a.first()) {
        if let Some(fr) = choice["finish_reason"].as_str() {
            out.finish_reason = fr.to_owned();
        }
        if let Some(s) = choice["delta"]["content"].as_str() {
            if !s.is_empty() {
                out.text.push_str(s);
                delta_text = Some(s.to_owned());
            }
        } else if let Some(s) = choice["message"]["content"].as_str() {
            if !s.is_empty() {
                out.text.push_str(s);
                delta_text = Some(s.to_owned());
            }
        }
    }
    Ok((delta_text, false))
}

/// Bearer tokens only go to `https://` origins, or to plain `http://` on loopback. The URL
/// must be a bare origin (+ path): no userinfo (`http://localhost@evil/` would send the token
/// to `evil`).
pub fn check_origin(url: &str) -> Result<()> {
    let (scheme, rest) = url.split_once("://").context("URL needs a scheme")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        bail!("refusing URL {url:?}: missing host or userinfo present");
    }
    let host = if let Some(v6) = authority.strip_prefix('[') {
        format!("[{}]", v6.split(']').next().unwrap_or_default())
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h).to_owned()
    };
    match scheme {
        "https" | "wss" => Ok(()),
        "http" | "ws" if matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]") => Ok(()),
        "http" | "ws" => bail!("refusing to send a token over plain {scheme} to {host}; use https://"),
        _ => bail!("URL must use http(s)://"),
    }
}

fn one() -> usize {
    1
}

#[derive(Clone)]
pub struct Api {
    base: String,
    token: String,
    agent: ureq::Agent,
}

impl std::fmt::Debug for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Api").field("base", &self.base).finish_non_exhaustive()
    }
}

impl Api {
    pub fn new(base: &str, token: &str) -> Result<Self> {
        let base = base.trim_end_matches('/').to_owned();
        check_origin(&base)?;
        let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(60)).build();
        Ok(Self { base, token: token.to_owned(), agent })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn call(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        let url = format!("{}{}", self.base, path);
        let backoffs = [250u64, 750, 1500];
        let mut attempt = 0usize;
        let resp = loop {
            let mut req = self.agent.request(method, &url);
            if !self.token.is_empty() {
                req = req.set("Authorization", &format!("Bearer {}", self.token));
            }
            let res = match body.as_ref() {
                Some(b) => req.send_json(b.clone()),
                None => req.call(),
            };
            match res {
                Err(ureq::Error::Transport(ref t))
                    if attempt < backoffs.len()
                        && matches!(
                            t.kind(),
                            ureq::ErrorKind::ConnectionFailed
                                | ureq::ErrorKind::Dns
                                | ureq::ErrorKind::ProxyConnect
                        ) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(backoffs[attempt]));
                    attempt += 1;
                }
                other => break other,
            }
        };
        match resp {
            Ok(r) => {
                if r.status() == 204 {
                    return Ok(Value::Null);
                }
                let text = r.into_string().context("read API response")?;
                if text.trim().is_empty() {
                    return Ok(Value::Null);
                }
                serde_json::from_str(&text).with_context(|| format!("parse API response from {path}"))
            }
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                let message = summarize_http_error(code, &text);
                if code == 402 {
                    if let Ok(v) = serde_json::from_str::<Value>(&message) {
                        if v["code"] == "insufficient_credits" {
                            return Err(InsufficientCredits {
                                available: v["available"].as_i64().unwrap_or(0),
                                required: v["required"].as_i64().unwrap_or(0),
                            }
                            .into());
                        }
                    }
                }
                Err(ApiStatus { status: code, message }.into())
            }
            Err(e) => Err(anyhow::Error::new(e).context(format!("{method} {url}"))),
        }
    }

    pub fn me(&self) -> Result<Value> {
        self.call("GET", "/v1/me", None)
    }

    pub fn credits(&self) -> Result<Credits> {
        Ok(serde_json::from_value(self.call("GET", "/v1/credits", None)?)?)
    }

    pub fn quote(&self, model: Option<&str>, prompt_tokens: usize, max_tokens: usize) -> Result<Quote> {
        let v = self.call("POST", "/v1/credits/quote", Some(json!({"model": model, "prompt_tokens": prompt_tokens, "max_tokens": max_tokens})))?;
        Ok(serde_json::from_value(v)?)
    }

    pub fn create_session(&self, model: Option<&str>, prompt_tokens: usize, max_tokens: usize) -> Result<SessionGrant> {
        // MB slicing on request (`LATENT0_SLICES`): every party's model is split by output rows
        // over that many cells, so each contributor downloads and holds ~1/slices of it
        let slices: Option<usize> = std::env::var("LATENT0_SLICES").ok().and_then(|v| v.parse().ok()).filter(|&s| s > 1);
        // region-aware placement (`LATENT0_REGION`): prefer workers in the requester's region
        let region = std::env::var("LATENT0_REGION").ok().filter(|r| !r.is_empty());
        // verification mode (`LATENT0_VERIFY_MODE`): auto | distributed | centralized
        let verify_mode = std::env::var("LATENT0_VERIFY_MODE").ok().filter(|v| !v.is_empty());
        let v = self.call("POST", "/v1/sessions", Some(json!({
            "model": model,
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "slices": slices,
            "region": region,
            "verify_mode": verify_mode,
        })))?;
        Ok(serde_json::from_value(v)?)
    }

    /// Keep this session's workers while generating (their hold is a short lease).
    pub fn renew_session(&self, session_id: &str) -> Result<()> {
        self.call("POST", &format!("/v1/sessions/{session_id}/renew"), Some(json!({})))?;
        Ok(())
    }

    pub fn settle(&self, session_id: &str, s: &Settlement) -> Result<Value> {
        self.call("POST", &format!("/v1/sessions/{session_id}/settle"), Some(serde_json::to_value(s)?))
    }

    /// A new token with `scopes` ⊆ {"inference", "contribute"} (needs a login token).
    pub fn create_token(&self, label: &str, scopes: &[&str]) -> Result<Value> {
        self.call("POST", "/v1/tokens", Some(json!({"label": label, "scopes": scopes})))
    }

    /// This account's live tokens (ids, labels, scopes; never the secrets). Needs `account`.
    pub fn list_tokens(&self) -> Result<Value> {
        self.call("GET", "/v1/tokens", None)
    }

    /// Revoke one of this account's tokens by id. Needs `account`.
    pub fn delete_token(&self, token_id: &str) -> Result<()> {
        self.call("DELETE", &format!("/v1/tokens/{token_id}"), None)?;
        Ok(())
    }

    pub fn usage(&self) -> Result<Value> {
        self.call("GET", "/v1/usage", None)
    }

    pub fn models(&self) -> Result<Value> {
        self.call("GET", "/v1/models", None)
    }

    /// List compute pools accessible to the authenticated account (`GET /v1/pools`).
    pub fn list_pools(&self) -> Result<Value> {
        self.call("GET", "/v1/pools", None)
    }

    /// Enroll a contributor worker into a target compute pool (`POST /v1/workers/enroll`).
    pub fn enroll_worker(&self, body: Value) -> Result<Value> {
        self.call("POST", "/v1/workers/enroll", Some(body))
    }

    /// Enroll an anonymous volunteer worker into the public network (`POST /v1/workers/enroll`
    /// without a bearer token). Work cannot be credited without an account or contribution token.
    pub fn enroll_worker_anonymous(api_url: &str, body: Value) -> Result<Value> {
        let api = Self::new(api_url, "")?;
        api.call("POST", "/v1/workers/enroll", Some(body))
    }

    /// Run hosted verified inference via `POST /v1/chat/completions` (OpenAI-compatible SSE
    /// streaming by default). Requires zero local model weights, shards, or Freivalds setup.
    pub fn chat_completions_stream(
        &self,
        body: &Value,
        on_delta: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<ChatCompletionResult> {
        use std::io::BufRead;
        let url = format!("{}/v1/chat/completions", self.base);
        let stream_agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(30))
            .timeout_read(std::time::Duration::from_secs(1800))
            .build();
        let req = stream_agent
            .post(&url)
            .set("Authorization", &format!("Bearer {}", self.token))
            .set("Accept", "text/event-stream, application/json");
        let resp = match req.send_json(body.clone()) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                let message = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
                    .unwrap_or(text);
                if code == 402 {
                    if let Ok(v) = serde_json::from_str::<Value>(&message) {
                        if v["code"] == "insufficient_credits" {
                            return Err(InsufficientCredits {
                                available: v["available"].as_i64().unwrap_or(0),
                                required: v["required"].as_i64().unwrap_or(0),
                            }
                            .into());
                        }
                    }
                }
                return Err(ApiStatus { status: code, message }.into());
            }
            Err(e) => return Err(anyhow::Error::new(e).context(format!("POST {url}"))),
        };

        let content_type = resp.content_type().to_ascii_lowercase();
        let mut out = ChatCompletionResult::default();
        if content_type.contains("text/event-stream") {
            let mut reader = std::io::BufReader::new(resp.into_reader());
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).context("read hosted SSE stream")?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let (delta, done) = apply_chat_sse_data(data, &mut out)?;
                    if let Some(d) = delta {
                        on_delta(&d)?;
                    }
                    if done {
                        break;
                    }
                }
            }
        } else {
            let text = resp.into_string().context("read hosted completion response")?;
            let (delta, _) = apply_chat_sse_data(&text, &mut out)?;
            if let Some(d) = delta {
                on_delta(&d)?;
            }
        }
        Ok(out)
    }

    pub fn register_worker(&self, worker_id: &str, public_key: &str, endpoint_url: &str, capabilities: &[String]) -> Result<Value> {
        self.call(
            "POST",
            "/v1/workers/register",
            Some(json!({"worker_id": worker_id, "public_key": public_key, "endpoint_url": endpoint_url, "capabilities": capabilities})),
        )
    }

    /// Returns the API's answer (`{state, latest_version, min_version}`; null from older APIs).
    /// An outdated worker gets an [`ApiStatus`] 426.
    pub fn heartbeat(&self, worker_id: &str, state: &str) -> Result<Value> {
        self.heartbeat_with_residency(worker_id, state, None)
    }

    /// Heartbeat carrying optional anonymized shard residency telemetry (`cache_hits`, `evictions`,
    /// `reloads`, `resident_models`) for scheduler visibility and `/stats` network metrics.
    pub fn heartbeat_with_residency(&self, worker_id: &str, state: &str, residency: Option<Value>) -> Result<Value> {
        let mut body = json!({"state": state});
        if let Some(res) = residency {
            body["residency"] = res;
        }
        self.call("POST", &format!("/v1/workers/{worker_id}/heartbeat"), Some(body))
    }

    /// Attest verified work: this worker signed `replies` receipts in verified job `job_id`.
    /// `part` names the cell (a worker holding several pieces of a job attests each).
    pub fn report_usage(&self, worker_id: &str, job_id: &str, part: &str, replies: u64) -> Result<()> {
        self.call("POST", &format!("/v1/workers/{worker_id}/usage"), Some(json!({"job_id": job_id, "part": part, "replies": replies})))?;
        Ok(())
    }

    /// A coordinator relay ticket for one of this account's workers (None: API has no key).
    pub fn worker_relay_ticket(&self, worker_id: &str) -> Result<Option<String>> {
        match self.call("POST", &format!("/v1/workers/{worker_id}/relay-ticket"), None) {
            Ok(v) => Ok(v["ticket"].as_str().map(str::to_owned)),
            Err(e) if e.downcast_ref::<ApiStatus>().is_some_and(|s| s.status == 501) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Revoke tokens on the server (logout). With a login token: any of this account's tokens;
    /// otherwise only the calling token itself. Returns how many were revoked.
    pub fn revoke_tokens(&self, tokens: &[String]) -> Result<u64> {
        let v = self.call("POST", "/v1/tokens/revoke", Some(json!({"tokens": tokens})))?;
        Ok(v["revoked"].as_u64().unwrap_or(0))
    }

    /// What is asking to sign in with `user_code` (name, address, age), before approving.
    pub fn lookup_device(&self, user_code: &str) -> Result<Value> {
        self.call("POST", "/v1/auth/device/lookup", Some(json!({"user_code": user_code})))
    }

    /// Approve (or deny) another device's login code with this account (user token).
    pub fn approve_device(&self, user_code: &str, deny: bool) -> Result<Value> {
        self.call("POST", "/v1/auth/device/approve", Some(json!({"user_code": user_code, "deny": deny})))
    }

    /// Start a device-code login (no token needed).
    pub fn start_device_login(base: &str, client_name: &str) -> Result<DeviceLogin> {
        let api = Self::new(base, "")?;
        match api.agent.post(&format!("{}/v1/auth/device", api.base)).send_json(json!({"client_name": client_name})) {
            Ok(r) => Ok(r.into_json()?),
            Err(ureq::Error::Status(code, r)) => Err(ApiStatus { status: code, message: r.into_string().unwrap_or_default() }.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Poll a device login until it is approved (returns `{user_id, user_token}`), denied,
    /// or expired. Honours the server's interval and `slow_down`.
    pub fn wait_device_login(base: &str, login: &DeviceLogin) -> Result<Value> {
        Self::wait_device_login_until(base, login, || false)?.context("device login cancelled")
    }

    /// As above, but lets an interactive client stop polling between requests.
    pub fn wait_device_login_until(
        base: &str,
        login: &DeviceLogin,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<Value>> {
        let api = Self::new(base, "")?;
        let mut interval = login.interval.max(1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(login.expires_in.max(1));
        loop {
            let next = (std::time::Instant::now() + std::time::Duration::from_secs(interval)).min(deadline);
            while let Some(remaining) = next.checked_duration_since(std::time::Instant::now()) {
                if cancelled() {
                    return Ok(None);
                }
                std::thread::sleep(remaining.min(std::time::Duration::from_millis(200)));
            }
            if cancelled() {
                return Ok(None);
            }
            match api.agent.post(&format!("{}/v1/auth/device/token", api.base)).send_json(json!({"device_code": login.device_code})) {
                Ok(r) => return Ok(Some(r.into_json()?)),
                Err(ureq::Error::Status(400, r)) => {
                    let v: Value = r.into_json().unwrap_or_default();
                    match v["error"].as_str().unwrap_or("") {
                        "authorization_pending" => {}
                        "slow_down" => interval = v["interval"].as_u64().unwrap_or(interval + 5),
                        "access_denied" => bail!("the login was denied"),
                        "expired_token" => bail!("the code expired; run `latent0 login` again"),
                        other => bail!("device login failed: {other}: {}", v["error_description"].as_str().unwrap_or("")),
                    }
                }
                Err(ureq::Error::Status(code, r)) => return Err(ApiStatus { status: code, message: r.into_string().unwrap_or_default() }.into()),
                // transient network errors: keep polling until the code expires
                Err(e) if std::time::Instant::now() < deadline => eprintln!("device login poll: {e}"),
                Err(e) => return Err(e.into()),
            }
            if std::time::Instant::now() >= deadline {
                bail!("the code expired; run `latent0 login` again");
            }
        }
    }

    /// Create an account (no token needed); returns `{user_id, user_token, contributor_token, api_token}`.
    pub fn signup(base: &str, email: Option<&str>) -> Result<Value> {
        let api = Self::new(base, "")?;
        let body = match email {
            Some(e) => json!({"email": e}),
            None => json!({}),
        };
        let r = api.agent.post(&format!("{}/v1/users", api.base)).send_json(body);
        match r {
            Ok(r) => Ok(r.into_json()?),
            Err(ureq::Error::Status(code, r)) => Err(ApiStatus { status: code, message: r.into_string().unwrap_or_default() }.into()),
            Err(e) => Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_never_go_to_remote_plain_http() {
        assert!(Api::new("http://api.example.com", "t").is_err());
        assert!(Api::new("http://10.0.0.5:8788", "t").is_err());
        assert!(Api::new("ftp://x", "t").is_err());
        assert!(Api::new("http://127.0.0.1:18789", "t").is_ok());
        assert!(Api::new("http://localhost:1", "t").is_ok());
        assert!(Api::new("https://api.latent0.com", "t").is_ok());
        assert!(Api::new("http://localhost:1@evil.example/", "t").is_err());
        assert!(Api::new("http://127.0.0.1@evil.example", "t").is_err());
        assert!(Api::new("http://[::1]:8788", "t").is_ok());
        assert!(check_origin("ws://10.1.1.1:9/v1").is_err());
    }

    #[test]
    fn insufficient_credits_is_a_typed_error() {
        let e: anyhow::Error = InsufficientCredits { available: 2, required: 9 }.into();
        assert_eq!(e.downcast_ref::<InsufficientCredits>(), Some(&InsufficientCredits { available: 2, required: 9 }));
    }

    #[test]
    fn hosted_sse_parser_handles_deltas_usage_and_errors() {
        let mut out = ChatCompletionResult::default();
        let (d1, done1) = apply_chat_sse_data(
            r#"{"model":"Qwen/Qwen2.5-7B-Instruct","choices":[{"delta":{"role":"assistant","content":"Hello "},"finish_reason":null}]}"#,
            &mut out,
        )
        .unwrap();
        assert_eq!(d1.as_deref(), Some("Hello "));
        assert!(!done1);

        let (d2, done2) = apply_chat_sse_data(
            r#"{"model":"Qwen/Qwen2.5-7B-Instruct","choices":[{"delta":{"content":"world"},"finish_reason":null}]}"#,
            &mut out,
        )
        .unwrap();
        assert_eq!(d2.as_deref(), Some("world"));
        assert!(!done2);

        let (d3, done3) = apply_chat_sse_data(
            r#"{"model":"Qwen/Qwen2.5-7B-Instruct","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":2},"latent0":{"verified":true,"receipts_verified":42}}"#,
            &mut out,
        )
        .unwrap();
        assert!(d3.is_none() && !done3);

        let (_, done4) = apply_chat_sse_data("[DONE]", &mut out).unwrap();
        assert!(done4);
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.finish_reason, "stop");
        assert_eq!((out.prompt_tokens, out.completion_tokens), (12, 2));
        assert_eq!(out.latent0["receipts_verified"], 42);

        let err = apply_chat_sse_data(r#"{"error":{"message":"no worker quorum"}}"#, &mut out).unwrap_err();
        assert!(err.to_string().contains("no worker quorum"));
    }

    #[test]
    fn summarize_http_error_strips_cloudflare_html_and_preserves_json() {
        let cf_502 = "<!DOCTYPE html><html><head><title>api.latent0.com | 502: Bad gateway</title></head><body>huge html</body></html>";
        let s = summarize_http_error(502, cf_502);
        assert!(s.contains("502: Bad gateway"), "got: {s}");
        assert!(s.contains("restarting"), "got: {s}");
        assert!(!s.contains("<!DOCTYPE") && !s.contains("<body>"), "leaked HTML: {s}");

        assert_eq!(
            summarize_http_error(401, r#"{"error":{"message":"invalid token"}}"#),
            "invalid token"
        );
        let long = "x".repeat(400);
        let trunc = summarize_http_error(500, &long);
        assert!(trunc.len() <= 204);
    }
}
