use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut items: Vec<_> = entries.filter_map(Result::ok).collect();
    items.sort_by_key(|e| e.path());
    for entry in items {
        let p = entry.path();
        if p.is_dir() {
            collect_files(root, &p, out);
        } else if p.is_file() {
            if let Ok(rel) = p.strip_prefix(root) {
                let web_path = format!("/{}", rel.to_string_lossy().replace('\\', "/"));
                out.push((web_path, p));
            }
        }
    }
}

fn mime_for(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if path.ends_with(".js") || path.ends_with(".mjs") {
        "application/javascript; charset=utf-8"
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else if path.ends_with(".png") {
        "image/png"
    } else if path.ends_with(".json") {
        "application/json"
    } else if path.ends_with(".ico") {
        "image/x-icon"
    } else if path.ends_with(".txt") || path.ends_with(".pub") {
        "text/plain; charset=utf-8"
    } else {
        "application/octet-stream"
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let web_build = manifest_dir.join("../../services/web/build");
    println!("cargo:rerun-if-changed={}", web_build.display());

    let mut files = Vec::new();
    if web_build.is_dir() {
        collect_files(&web_build, &web_build, &mut files);
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dest = out_dir.join("embedded_web.rs");
    let mut f = fs::File::create(&dest).expect("create embedded_web.rs");

    writeln!(f, "pub fn get_asset(path: &str) -> Option<(&'static str, &'static [u8])> {{").unwrap();
    writeln!(f, "    match path {{").unwrap();
    for (web_path, fs_path) in &files {
        let abs = fs::canonicalize(fs_path).unwrap_or_else(|_| fs_path.clone());
        let mime = mime_for(web_path);
        writeln!(
            f,
            "        {:?} => Some(({:?}, include_bytes!({:?}))),",
            web_path,
            mime,
            abs.to_string_lossy()
        )
        .unwrap();
    }
    if files.is_empty() {
        writeln!(
            f,
            "        \"/index.html\" => Some((\"text/html; charset=utf-8\", b\"<!doctype html><html><body><h1>Latent0 Local Server</h1><p>Build services/web to embed the dashboard UI.</p></body></html>\")),"
        )
        .unwrap();
    }
    writeln!(f, "        _ => None,").unwrap();
    writeln!(f, "    }}").unwrap();
    writeln!(f, "}}").unwrap();
}
