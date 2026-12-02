//! SHA-256 vs BLAKE3 throughput on shard-sized buffers (this machine).
fn main() {
    let buf: Vec<u8> = (0..64u32 << 20).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let mb = buf.len() as f64 / 1e6;
    let t = std::time::Instant::now();
    let a = latent0_registry::digest_str(&buf);
    let sha = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let b = blake3::hash(&buf);
    let b1 = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let mut h = blake3::Hasher::new();
    h.update_rayon(&buf);
    let c = h.finalize();
    let bn = t.elapsed().as_secs_f64();
    assert_eq!(b, c);
    println!("sha256 {:.0} MB/s | blake3 1 thread {:.0} MB/s | blake3 rayon {:.0} MB/s ({} {})", mb / sha, mb / b1, mb / bn, &a[..14], &b.to_hex()[..8]);
}
