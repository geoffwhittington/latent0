//! Time streaming (read + verify + assemble) a registered kernel, as the client does for
//! Freivalds sets: `cargo run --release --example kernel_stream_bench -- <digest> [registry dir]`.
use anyhow::Result;
use std::time::Instant;

fn main() -> Result<()> {
    let digest = std::env::args().nth(1).expect("manifest digest (sha256:...)");
    let dir = std::env::args().nth(2).unwrap_or_else(|| ".latent0-registry".into());
    let store = latent0_engine::registry::Store::open(dir)?;
    let man = store.load_verified(&digest)?;
    let (mut read_s, mut bytes) = (0f64, 0u64);
    let t = Instant::now();
    let mut layers = 0;
    latent0_engine::registry::stream_kernel(&man, None, |d| {
        let t = Instant::now();
        let r = latent0_engine::registry::read_store_payload_unhashed(&store, &man, d);
        read_s += t.elapsed().as_secs_f64();
        if let Ok(b) = &r {
            bytes += b.len() as u64;
        }
        r
    }, |_layer, v| {
        layers += 1;
        std::hint::black_box(&v);
        Ok(())
    })?;
    let all = t.elapsed().as_secs_f64();
    println!("{layers} layers, {:.1} GB in {all:.1}s: read {read_s:.1}s, verify+assemble {:.1}s", bytes as f64 / 1e9, all - read_s);
    Ok(())
}
