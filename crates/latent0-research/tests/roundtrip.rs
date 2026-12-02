//! End-to-end: encrypt -> isolated process -> decrypt via the real binary, versus baseline.
use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_latent0-research")
}

fn run(dir: &PathBuf, args: &[&str]) -> String {
    let out = Command::new(bin())
        .args(args)
        .current_dir(dir)
        .env("LATENT0_KEY", dir.join("keys/private.key"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

fn prediction(s: &str) -> String {
    let mut lines = s.lines().skip_while(|l| !l.starts_with("Recovered next-token prediction"));
    lines.nth(1).unwrap().to_string()
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("latent0-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn roundtrip_matches_baseline() {
    let d = tmpdir("rt");
    for text in ["The capital of Finland is", "A customer has a balance of 85000 euros."] {
        let base = prediction(&run(&d, &["baseline", text]));
        run(&d, &["encrypt", text, "--output", "in.latent0"]);
        let p = run(&d, &["process", "in.latent0", "out.latent0"]);
        assert!(p.contains("Complete."));
        let dec = run(&d, &["decrypt", "out.latent0", "--output", "resp.txt"]);
        assert_eq!(prediction(&dec), base, "{text}");
        assert_eq!(std::fs::read_to_string(d.join("resp.txt")).unwrap().trim(), base);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn malformed_payloads_rejected() {
    use latent0::payload::Payload;
    assert!(Payload::from_bytes(b"garbage").is_err());
    let d = tmpdir("bad");
    run(&d, &["encrypt", "Hello world", "--output", "in.latent0"]);
    let good = std::fs::read(d.join("in.latent0")).unwrap();
    assert!(Payload::from_bytes(&good).is_ok());
    assert!(Payload::from_bytes(&good[..good.len() - 4]).is_err(), "truncated");
    let mut extra = good.clone();
    extra.push(0);
    assert!(Payload::from_bytes(&extra).is_err(), "trailing bytes");
    let mut nan = good.clone();
    let n = nan.len();
    nan[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Payload::from_bytes(&nan).is_err(), "NaN");
    let mut huge = good.clone();
    let s = String::from_utf8_lossy(&huge).to_string();
    let pos = s.find("\"shape\":[").unwrap() + 9;
    huge[pos] = b'9'; // inflate the row count -> shape/length mismatch
    assert!(Payload::from_bytes(&huge).is_err(), "shape mismatch");
    // processing an output payload as input must fail
    let out = Command::new(bin()).args(["decrypt", "in.latent0"]).current_dir(&d).env("LATENT0_KEY", d.join("keys/private.key")).output().unwrap();
    assert!(!out.status.success());
    let _ = std::fs::remove_dir_all(&d);
}
