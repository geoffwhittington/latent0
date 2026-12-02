//! # Latent0 SDK
//!
//! Everything the `latent0` CLI and the desktop app do, as a library:
//!
//! * [`Api`]: accounts, scoped tokens (`inference`, `contribute`, or both), credits, usage,
//!   worker registration and client sessions on the account API.
//! * [`PrivateClient`]: private inference with the client on this device. The prompt never
//!   leaves it; workers get Shamir shares; every outsourced linear map is Freivalds-checked.
//! * [`Contributor`]: contribute compute from this process (no separate worker program);
//!   earn credits for client-verified work only.
//! * [`run_prompt`]: pay with credits, or contribute until enough credits are earned, then run.
//!
//! The wire protocols are documented in `docs/CREDITS_AND_SDK.md` so other languages can
//! implement the same client or contributor.

/// This release (the `latent0` product version workers report to the network).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Effective worker version reported to the network. Defaults to [`VERSION`];
/// `LATENT0_TEST_WORKER_VERSION` is a test-only override for end-to-end upgrade tests.
pub fn effective_version() -> String {
    std::env::var("LATENT0_TEST_WORKER_VERSION")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| VERSION.to_owned())
}

/// The secret-sharing wire protocol this build speaks.
pub const PROTOCOL: &str = latent0_registry::PROTOCOL;

/// Capabilities that identify this build to the account API's version policy.
pub fn version_capabilities() -> Vec<String> {
    vec![format!("version:{}", effective_version()), format!("protocol:{PROTOCOL}")]
}

/// `a` is newer than `b` (dotted numeric versions; unreadable ones never are).
pub fn newer(a: &str, b: &str) -> bool {
    let p = |v: &str| -> Option<Vec<u64>> { v.trim().trim_start_matches('v').split(['-', '+']).next()?.split('.').map(|x| x.parse().ok()).collect() };
    matches!((p(a), p(b)), (Some(x), Some(y)) if x > y)
}

pub mod api;
pub mod contributor;
pub mod inference;
pub mod openai;
pub mod profile;
pub mod run;
pub mod updater;

pub use api::{Api, ApiStatus, ChatCompletionResult, Credits, DeviceLogin, InsufficientCredits, Quote, SessionGrant, Settlement, WorkerRef, WorkerUsage};
pub use contributor::{Contributor, ContributorConfig, ContributorEvent};
pub use inference::{ChatMessage, Completion, DraftMode, DraftOptions, PrivateClient, chat_prompt, vlm_prompt};
pub use profile::{Credentials, Profile, config_dir};
pub use run::{RunEvent, RunOptions, RunOutcome, run_prompt};
