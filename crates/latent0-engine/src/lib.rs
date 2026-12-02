#[cfg(feature = "ckks")]
pub mod engine;
#[cfg(feature = "ckks")]
pub mod dist;
pub mod matrices;
#[cfg_attr(not(feature = "ckks"), allow(unused_imports, dead_code, irrefutable_let_patterns, unreachable_code, unreachable_patterns))]
pub mod full;
pub mod mpc;
pub mod ss;
pub mod compact_wire;
pub mod fvpool;
pub mod dist_fv;
pub mod channel;
pub mod cli;
pub mod daemon;
pub mod node;
pub mod shard;
pub mod registry;
pub mod q8_draft;
pub mod mtp_draft;
pub mod lookup_draft;
pub mod attn_fetch;
pub mod spec;
pub mod constrain;
pub mod models;
pub mod tee;
pub use latent0_worker::cache;
pub use latent0_verify as verify;
pub use latent0_worker::worker;

/// Model id: `$LATENT0_MODEL` or SmolLM2-135M-Instruct. Must be a Llama-architecture model.
pub fn model_id() -> String {
    std::env::var("LATENT0_MODEL").unwrap_or_else(|_| latent0::model::DEFAULT_MODEL_ID.to_string())
}
