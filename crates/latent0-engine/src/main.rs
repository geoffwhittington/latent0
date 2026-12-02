//! `latent0-ckks`: the engine's experiment CLI (see `latent0_engine::cli`). The product binary
//! is `latent0` (apps/cli), which runs the same commands in-process.
fn main() -> anyhow::Result<()> {
    latent0_engine::cli::main_with_args(std::env::args_os())
}
