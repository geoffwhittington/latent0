//! Probe: rectangular shapes, replicated layout, memory of prepared operands.
use latent0_engine::engine::*;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut rng = 12345u64;
    let mut rnd = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % 2000) as f64 / 1000.0 - 1.0 };
    let shapes = [(960usize, 576usize), (576, 576), (3072, 576), (576, 1536)];
    let ws: Vec<Vec<f32>> = shapes.iter().map(|&(r, c)| (0..r * c).map(|_| (rnd() * 0.2) as f32).collect()).collect();
    let t = Instant::now();
    let layouts: Vec<_> = shapes.iter().map(|&(r, c)| operand_layout(r, c, 2)).collect();
    let el = galois_elements(&layouts);
    let mut client = Client::new([3u8; 32]);
    let keys = client.rotation_keys(&el)?;
    let kb: usize = keys.iter().map(|k| k.1.len()).sum();
    println!("galois elements {} keys {:.1} MB keygen {:.2}s", el.len(), kb as f64 / 1e6, t.elapsed().as_secs_f64());
    let server = Server::new(&keys)?;
    let mut lins = Vec::new();
    for (i, &(r, c)) in shapes.iter().enumerate() {
        let r0 = rss_bytes();
        let t = Instant::now();
        let lin = server.linear(&ws[i], r, c)?;
        let enc_s = t.elapsed().as_secs_f64();
        let mem = rss_bytes() as f64 - r0 as f64;
        let x: Vec<f64> = (0..c).map(|_| rnd() * 3.0).collect();
        let cts = client.encrypt(&x)?;
        let nin = cts.len();
        let t = Instant::now();
        let out = server.apply(&lin, cts)?;
        let mv = t.elapsed().as_secs_f64();
        let y = client.decrypt(&out, r)?;
        let err = (0..r).map(|row| { let w: f64 = (0..c).map(|k| ws[i][row * c + k] as f64 * x[k]).sum(); (w - y[row]).abs() }).fold(0.0, f64::max);
        println!("{r}x{c}: cts {nin}->{} encode {:.2}s (+{:.0} MB) matvec {:.3}s max err {:.2e}", out.len(), enc_s, mem / 1e6, mv, err);
        lins.push(lin);
    }
    println!("rss total {:.2} GB", rss_bytes() as f64 / 1e9);
    Ok(())
}
