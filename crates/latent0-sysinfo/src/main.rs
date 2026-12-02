//! `latent0-sysinfo [PATH...]`: print the resource inventory as JSON (disk figures for each PATH,
//! default: the current directory and the Hugging Face cache).
fn main() {
    let mut paths: Vec<std::path::PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    if paths.is_empty() {
        paths.push(".".into());
        if let Some(h) = std::env::var_os("HOME") {
            paths.push(std::path::Path::new(&h).join(".cache/huggingface"));
        }
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    println!("{}", serde_json::to_string_pretty(&latent0_sysinfo::inventory(&refs)).unwrap());
}
