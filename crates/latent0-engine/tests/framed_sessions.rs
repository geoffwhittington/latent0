//! The persistent party host's framing, exercised against the real `ss-party` child
//! (`LATENT0_WORKER_SESSIONS=framed`): every session, including one that sends no bytes,
//! must end with the child's own end-of-session marker, and the host must stay usable.
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

#[test]
fn empty_and_aborted_sessions_are_acknowledged_and_the_host_survives() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_latent0-ckks"))
        .args(["ss-party", "--id", "0"])
        .env_clear()
        .env("LATENT0_WORKER_SESSIONS", "framed")
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // watchdog: a hang (the bug this guards against) fails the test instead of blocking it
    let pid = child.id();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watch = done.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(30));
        if !watch.load(std::sync::atomic::Ordering::SeqCst) {
            let _ = Command::new("kill").arg(pid.to_string()).status();
        }
    });
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    assert_eq!(read_u32(&mut stdout), 0x4c305353, "startup marker");
    let mut identity = [0u8; 32];
    stdout.read_exact(&mut identity).unwrap();

    // 1. empty sessions (client connected and closed at once), twice in a row
    for _ in 0..2 {
        stdin.write_all(&0u32.to_le_bytes()).unwrap();
        stdin.flush().unwrap();
        assert_eq!(read_u32(&mut stdout), 0, "empty session must be acknowledged");
    }
    // 2. a session with garbage instead of a Noise handshake: the child ends it (error),
    //    sends its end marker, and drains the input up to the host's end marker
    let junk = [7u8; 40];
    stdin.write_all(&(junk.len() as u32).to_le_bytes()).unwrap();
    stdin.write_all(&junk).unwrap();
    stdin.write_all(&0u32.to_le_bytes()).unwrap();
    stdin.flush().unwrap();
    loop {
        let len = read_u32(&mut stdout);
        if len == 0 {
            break;
        }
        let mut skip = vec![0u8; len as usize];
        stdout.read_exact(&mut skip).unwrap();
    }
    // 3. still alive: another empty session is acknowledged
    stdin.write_all(&0u32.to_le_bytes()).unwrap();
    stdin.flush().unwrap();
    assert_eq!(read_u32(&mut stdout), 0);
    // closing the pipe shuts the host down cleanly
    drop(stdin);
    assert!(child.wait().unwrap().success());
    done.store(true, std::sync::atomic::Ordering::SeqCst);
}
