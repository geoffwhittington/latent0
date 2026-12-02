//! Shared domain logic for the unified Latent0 distributed inference platform.
//!
//! Used by:
//! - `apps/cli` (`latent0` unified binary & standalone local server)
//! - `services/api` (hosted PostgreSQL/Redis API gateway)
//! - `crates/latent0-sdk` (client SDK & worker runtime)
//! - `apps/desktop` (desktop runtime controller)
//!
//! Centralizing pools, cross-pool permissions, routing policy evaluation, worker enrollment,
//! credit accounting, model lifecycle, and authorization-scoped statistics here ensures
//! zero duplicated business logic across CLI, hosted server, local server, web, and desktop.

pub mod credits;
pub mod enrollment;
pub mod models;
pub mod pools;
pub mod routing;
pub mod stats;
pub mod store;
