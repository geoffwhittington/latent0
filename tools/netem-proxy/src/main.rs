//! `latent0-netem-proxy`: a userspace TCP proxy that simulates a WAN link without root
//! (`tc netem` needs CAP_NET_ADMIN, which the benchmark box does not grant).
//!
//! Every byte that crosses the proxy is delivered `delay` later in each direction, so a
//! request/response through it costs one extra RTT of `2 × delay`. Optional jitter is
//! uniform in `[0, jitter]` and never reorders bytes (TCP would not either). An optional
//! bandwidth cap serialises each direction at `mbps` (transmission time + queueing).
//!
//! ```text
//! latent0-netem-proxy --listen 127.0.0.1:28788 --upstream 127.0.0.1:18788 --delay-ms 25
//! ```
//!
//! Limits (documented in results): no packet loss model, no TCP slow-start/congestion
//! effects beyond what the real loopback socket does, and per-direction delay is applied
//! per read() chunk, not per packet. Good for round-trip-bound protocols; it understates
//! the cost of large transfers over lossy links.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
struct Link {
    delay: Duration,
    jitter: Duration,
    /// bytes per second; 0 = unlimited
    bytes_per_s: f64,
}

fn usage() -> ! {
    eprintln!(
        "usage: latent0-netem-proxy --listen ADDR --upstream ADDR [--delay-ms D] [--jitter-ms J] [--mbps B]\n\
         one-way delay D (each direction), uniform jitter in [0,J] without reordering, bandwidth cap B Mbit/s"
    );
    std::process::exit(2)
}

fn main() {
    let mut listen = None;
    let mut upstream = None;
    let mut link = Link { delay: Duration::ZERO, jitter: Duration::ZERO, bytes_per_s: 0.0 };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--listen" => listen = Some(v()),
            "--upstream" => upstream = Some(v()),
            "--delay-ms" => link.delay = Duration::from_secs_f64(v().parse::<f64>().unwrap_or_else(|_| usage()) / 1e3),
            "--jitter-ms" => link.jitter = Duration::from_secs_f64(v().parse::<f64>().unwrap_or_else(|_| usage()) / 1e3),
            "--mbps" => link.bytes_per_s = v().parse::<f64>().unwrap_or_else(|_| usage()) * 1e6 / 8.0,
            _ => usage(),
        }
    }
    let (Some(listen), Some(upstream)) = (listen, upstream) else { usage() };
    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| {
        eprintln!("bind {listen}: {e}");
        std::process::exit(1)
    });
    eprintln!("netem-proxy {listen} -> {upstream}: {link:?}");
    for (n, client) in listener.incoming().enumerate() {
        let Ok(client) = client else { continue };
        let upstream = upstream.clone();
        std::thread::spawn(move || {
            let server = match TcpStream::connect(&upstream) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("connect {upstream}: {e}");
                    return;
                }
            };
            let _ = client.set_nodelay(true);
            let _ = server.set_nodelay(true);
            let seed = 0x9e37_79b9_7f4a_7c15u64 ^ n as u64;
            pipe(client.try_clone().unwrap(), server.try_clone().unwrap(), link, seed, trace(n, "up"));
            pipe(server, client, link, seed.rotate_left(17), trace(n, "down"));
        });
    }
}

static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// `NETEM_TRACE=1`: log every chunk as `conn dir t_ms bytes` on stderr (diagnostics only).
fn trace(conn: usize, dir: &'static str) -> Option<(usize, &'static str)> {
    START.get_or_init(Instant::now);
    std::env::var_os("NETEM_TRACE").map(|_| (conn, dir))
}

/// One direction: a reader thread timestamps chunks, a writer thread releases them when due.
fn pipe(mut from: TcpStream, mut to: TcpStream, link: Link, mut seed: u64, tr: Option<(usize, &'static str)>) {
    let (tx, rx) = mpsc::channel::<(Instant, Vec<u8>)>();
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 64 << 10];
        let mut link_free = Instant::now();
        let mut last_due = Instant::now();
        loop {
            let n = match from.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            let now = Instant::now();
            if let Some((c, d)) = tr {
                eprintln!("{c} {d} {:.3} {n}", now.duration_since(*START.get().unwrap()).as_secs_f64() * 1e3);
            }
            let mut depart = now;
            if link.bytes_per_s > 0.0 {
                depart = link_free.max(now) + Duration::from_secs_f64(n as f64 / link.bytes_per_s);
                link_free = depart;
            }
            let mut extra = Duration::ZERO;
            if !link.jitter.is_zero() {
                // xorshift64*: deterministic per connection, no dependency
                seed ^= seed >> 12;
                seed ^= seed << 25;
                seed ^= seed >> 27;
                let u = (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64;
                extra = link.jitter.mul_f64(u);
            }
            // never reorder: a chunk is due no earlier than the one before it
            let due = (depart + link.delay + extra).max(last_due);
            last_due = due;
            if tx.send((due, buf[..n].to_vec())).is_err() {
                break;
            }
        }
        let _ = from.shutdown(Shutdown::Read);
    });
    std::thread::spawn(move || {
        while let Ok((due, chunk)) = rx.recv() {
            let now = Instant::now();
            if due > now {
                std::thread::sleep(due - now);
            }
            if to.write_all(&chunk).is_err() {
                break;
            }
        }
        let _ = to.shutdown(Shutdown::Write);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proxied_echo(link: Link) -> (TcpStream, std::thread::JoinHandle<()>) {
        let echo = TcpListener::bind("127.0.0.1:0").unwrap();
        let echo_addr = echo.local_addr().unwrap();
        let h = std::thread::spawn(move || {
            let (mut s, _) = echo.accept().unwrap();
            let mut b = [0u8; 4096];
            while let Ok(n) = s.read(&mut b) {
                if n == 0 || s.write_all(&b[..n]).is_err() {
                    break;
                }
            }
        });
        let front = TcpListener::bind("127.0.0.1:0").unwrap();
        let front_addr = front.local_addr().unwrap();
        std::thread::spawn(move || {
            let (c, _) = front.accept().unwrap();
            let s = TcpStream::connect(echo_addr).unwrap();
            pipe(c.try_clone().unwrap(), s.try_clone().unwrap(), link, 1, None);
            pipe(s, c, link, 2, None);
        });
        let c = TcpStream::connect(front_addr).unwrap();
        c.set_nodelay(true).unwrap();
        (c, h)
    }

    #[test]
    fn round_trip_costs_twice_the_one_way_delay_and_preserves_bytes() {
        let link = Link { delay: Duration::from_millis(20), jitter: Duration::from_millis(5), bytes_per_s: 0.0 };
        let (mut c, _h) = proxied_echo(link);
        let mut rtts = Vec::new();
        for i in 0..10u8 {
            let msg = [i; 100];
            let t = Instant::now();
            c.write_all(&msg).unwrap();
            let mut got = [0u8; 100];
            c.read_exact(&mut got).unwrap();
            rtts.push(t.elapsed());
            assert_eq!(got, msg);
        }
        for r in rtts {
            assert!(r >= Duration::from_millis(40), "{r:?}");
            assert!(r < Duration::from_millis(80), "{r:?}");
        }
    }

    #[test]
    fn bandwidth_cap_serialises_large_transfers() {
        // 8 Mbit/s = 1 MB/s: 200 kB each way takes >= 0.2 s per direction
        let link = Link { delay: Duration::ZERO, jitter: Duration::ZERO, bytes_per_s: 1e6 };
        let (mut c, _h) = proxied_echo(link);
        let msg = vec![7u8; 200_000];
        let t = Instant::now();
        let mut w = c.try_clone().unwrap();
        let m2 = msg.clone();
        let wh = std::thread::spawn(move || w.write_all(&m2).unwrap());
        let mut got = vec![0u8; msg.len()];
        c.read_exact(&mut got).unwrap();
        wh.join().unwrap();
        assert_eq!(got, msg);
        assert!(t.elapsed() >= Duration::from_millis(200), "{:?}", t.elapsed());
    }
}
