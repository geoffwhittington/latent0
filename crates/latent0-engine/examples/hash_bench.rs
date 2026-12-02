fn main() {
    let data = vec![7u8; 64 << 20];
    for (name, f) in [("sha256", latent0_engine::registry::digest_str as fn(&[u8]) -> String), ("blake3", latent0_engine::registry::round_digest_str)] {
        let t = std::time::Instant::now();
        let d = f(&data);
        println!("{name} {:.0} MB/s ({})", 64.0 / t.elapsed().as_secs_f64(), &d[..16]);
    }
}
