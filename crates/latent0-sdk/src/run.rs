//! Pay for a prompt with credits, or earn them first by contributing (`--contribute`).
//!
//! 1. Quote the worst case (`max_tokens` all generated) and compare with available credits.
//! 2. Not enough and contributing: start the contributor, wait for verified earnings (or the
//!    `max_wait` deadline: then return [`RunOutcome::InsufficientCredits`]; nothing is charged).
//! 3. Reserve and get a quorum (`POST /v1/sessions`), run the verified client here, settle:
//!    the actual cost is charged, the rest of the reservation is released, and the workers
//!    are paid for their verified replies.

use crate::api::{Api, InsufficientCredits, Settlement};
use crate::inference::{Completion, PrivateClient};
use anyhow::Result;
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum RunEvent {
    Balance { available: i64, required: i64 },
    /// not enough credits: contribution starts (the callback was invoked)
    Contributing,
    /// available credits changed while waiting
    Earned { delta: i64, available: i64, required: i64 },
    /// still waiting for credits (periodic)
    Waiting { available: i64, required: i64, elapsed: Duration },
    /// waiting for an eligible worker quorum (HTTP 503 from session scheduler)
    WaitingForWorkers { reason: String, elapsed: Duration },
    /// credits reserved and a quorum assigned; the private client is running
    Running { session_id: String, reserved: i64, workers: usize },
    /// `charged` is final unless `pending_attestation`: then it is the client's claim and the
    /// final charge (≤ the reservation) follows once workers' attested replies are in
    Settled { charged: i64, released: i64, pending_attestation: bool },
}

#[derive(Debug)]
pub enum RunOutcome {
    Completed { completion: Completion, settlement: Value, waited: Duration },
    /// gave up (no `--contribute`, or the deadline passed); nothing was charged
    InsufficientCredits { available: i64, required: i64, waited: Duration },
}

pub struct RunOptions<'a> {
    pub model: Option<String>,
    pub max_tokens: usize,
    /// called once when credits are insufficient; None = do not contribute
    pub start_contributing: Option<&'a mut dyn FnMut() -> Result<()>>,
    pub max_wait: Option<Duration>,
    pub poll: Duration,
    /// VLM: an image (PNG/JPEG bytes) for a prompt built with `PrivateClient::prompt(.., true)`
    pub image: Option<Vec<u8>>,
    /// Structured output: the answer is a JSON value conforming to this schema
    pub json_schema: Option<Value>,
}

/// Run `prompt` (already templated) with credits, contributing first if needed and allowed.
pub fn run_prompt(
    api: &Api,
    coordinator_url: &str,
    client: &PrivateClient,
    prompt: &str,
    mut opts: RunOptions,
    on_event: &mut dyn FnMut(RunEvent),
    on_text: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<RunOutcome> {
    let model = opts.model.clone().unwrap_or_else(|| client.model_id().to_owned());
    // reject a malformed image prompt before any credits are reserved
    client.check_image_prompt(prompt, opts.image.is_some())?;
    let prompt_tokens = client.count_tokens(prompt)?;
    let t0 = Instant::now();
    // local-first: the whole model fits and runs on this device; nothing is sent, nothing charged
    if opts.image.is_none() && opts.json_schema.is_none() && client.local_first() {
        let completion = client.generate_local(prompt, opts.max_tokens, on_text)?;
        return Ok(RunOutcome::Completed { completion, settlement: serde_json::json!({"local": true, "charged": 0}), waited: t0.elapsed() });
    }
    let mut contributing = false;
    let mut last_available = i64::MIN;
    let mut last_wait_note = Instant::now();
    let mut warned_quorum = false;
    loop {
        let q = api.quote(Some(&model), prompt_tokens, opts.max_tokens)?;
        if last_available == i64::MIN {
            on_event(RunEvent::Balance { available: q.available, required: q.reserve });
        } else if q.available != last_available {
            on_event(RunEvent::Earned { delta: q.available - last_available, available: q.available, required: q.reserve });
        }
        last_available = q.available;
        if q.sufficient {
            match api.create_session(Some(&model), prompt_tokens, opts.max_tokens) {
                Ok(grant) => {
                    on_event(RunEvent::Running { session_id: grant.session_id.clone(), reserved: grant.reserved, workers: grant.workers.len() });
                    let waited = t0.elapsed();
                    // the verified text already handed to the caller (charged even if the session
                    // ends early, e.g. the caller disconnects mid-stream)
                    let mut delivered = String::new();
                    // renew the workers' short lease while generating (a dead client stops
                    // renewing and its workers return to the pool within the lease)
                    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let renewer = {
                        let (api, id, stop) = (api.clone(), grant.session_id.clone(), stop.clone());
                        // at half the API's lease (at most every 45 s)
                        let every = Duration::from_secs(grant.worker_lease_s.map_or(45, |l| (l / 2).clamp(10, 45)));
                        std::thread::spawn(move || {
                            let mut last = Instant::now();
                            while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                                std::thread::sleep(Duration::from_millis(250));
                                if last.elapsed() >= every {
                                    let _ = api.renew_session(&id);
                                    last = Instant::now();
                                }
                            }
                        })
                    };
                    let result = client.generate_structured(&grant, coordinator_url, prompt, opts.image.as_deref(), opts.json_schema.as_ref(), opts.max_tokens, &mut |d: &str| {
                        delivered.push_str(d);
                        on_text(d)
                    });
                    stop.store(true, std::sync::atomic::Ordering::SeqCst);
                    let _ = renewer.join();
                    let settlement = match &result {
                        Ok(c) => Settlement {
                            job_id: c.report["job_id"].as_str().map(str::to_owned),
                            prompt_tokens: c.prompt_tokens as i64,
                            completion_tokens: c.completion_tokens as i64,
                            workers: c.worker_usage.clone(),
                            outcome: "completed".into(),
                        },
                        // the session failed before any text: nothing is charged
                        Err(_) if delivered.is_empty() => Settlement { outcome: "failed".into(), ..Default::default() },
                        // it ended after delivering text: pay for what was delivered (workers are
                        // paid from their attested replies)
                        Err(e) => Settlement {
                            job_id: e.downcast_ref::<latent0_engine::daemon::FailedJob>().map(|j| j.0.clone()),
                            prompt_tokens: prompt_tokens as i64,
                            completion_tokens: client.count_tokens(&delivered).unwrap_or(0) as i64,
                            workers: Vec::new(),
                            outcome: "aborted".into(),
                        },
                    };
                    let settled = api.settle(&grant.session_id, &settlement)?;
                    on_event(RunEvent::Settled {
                        charged: settled["charged"].as_i64().unwrap_or(0),
                        released: settled["released"].as_i64().unwrap_or(0),
                        pending_attestation: settled["state"] == "settling",
                    });
                    return Ok(RunOutcome::Completed { completion: result?, settlement: settled, waited });
                }
                // another reservation (or a charge) got in between: wait like any shortfall
                Err(e) if e.downcast_ref::<InsufficientCredits>().is_some() => {}
                Err(e) if e.downcast_ref::<crate::api::ApiStatus>().is_some_and(|s| s.status == 503) => {
                    // no quorum right now: retry within the wait budget (--max-wait, else
                    // LATENT0_QUORUM_WAIT_S, default 120 s), then fail with the API's reason
                    let budget = opts.max_wait.unwrap_or_else(|| Duration::from_secs(std::env::var("LATENT0_QUORUM_WAIT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(120)));
                    if t0.elapsed() >= budget {
                        return Err(e.context(format!("no worker quorum for {model} within {}s", budget.as_secs())));
                    }
                    if !warned_quorum || last_wait_note.elapsed() >= Duration::from_secs(15) {
                        let reason = e
                            .downcast_ref::<crate::api::ApiStatus>()
                            .map(|s| {
                                serde_json::from_str::<Value>(&s.message)
                                    .ok()
                                    .and_then(|v| v["error"]["message"].as_str().or_else(|| v["error"].as_str()).map(str::to_owned))
                                    .unwrap_or_else(|| s.message.trim().to_owned())
                            })
                            .unwrap_or_else(|| format!("{e:#}"));
                        on_event(RunEvent::WaitingForWorkers { reason, elapsed: t0.elapsed() });
                        warned_quorum = true;
                        last_wait_note = Instant::now();
                    }
                    std::thread::sleep(opts.poll);
                    continue;
                }
                Err(e) => return Err(e),
            }
        } else {
            match opts.start_contributing.as_mut() {
                None => return Ok(RunOutcome::InsufficientCredits { available: q.available, required: q.reserve, waited: t0.elapsed() }),
                Some(start) if !contributing => {
                    start()?;
                    contributing = true;
                    on_event(RunEvent::Contributing);
                }
                Some(_) => {}
            }
        }
        if opts.max_wait.is_some_and(|w| t0.elapsed() >= w) {
            return Ok(RunOutcome::InsufficientCredits { available: last_available, required: q.reserve, waited: t0.elapsed() });
        }
        if last_wait_note.elapsed() >= Duration::from_secs(30) {
            on_event(RunEvent::Waiting { available: last_available, required: q.reserve, elapsed: t0.elapsed() });
            last_wait_note = Instant::now();
        }
        std::thread::sleep(opts.poll);
    }
}
