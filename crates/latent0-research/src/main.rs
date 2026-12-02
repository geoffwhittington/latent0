//! `latent0-research`: experiment 1 on its own. The product binary is `latent0` (apps/cli),
//! which runs these commands and the engine commands in-process.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    latent0::cli::main_with_args(args, &|engine_args| {
        let exe = std::env::current_exe()?.with_file_name("latent0-ckks");
        anyhow::ensure!(exe.exists(), "{} is not built (run ./setup.sh)", exe.display());
        let st = std::process::Command::new(exe).args(engine_args).status()?;
        std::process::exit(st.code().unwrap_or(1));
    })
}
