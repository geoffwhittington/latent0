//! Micro-profiler for Priority 1: Crypto & Serialization critical-path components
//! on exact Qwen3-30B-A3B (`width=3`, 48 layers + `lm_head`) pass shapes.
//!
//! Run with:
//!   cargo test --release -p latent0-engine --test crypto_ser_profile -- --ignored --nocapture

use latent0_engine::{channel, ss};
use latent0_field::{
    P, compact_decode, compact_decode_packed, compact_encode, compact_high_bits, expand_seed,
    lagrange_at_zero, make_seeded_shamir, pack_fixed, to_signed, unpack_fixed,
};
use rand::SeedableRng;
use std::io::{Read, Write};
use std::time::Instant;

fn synthetic_f64(len: usize, seed: u64) -> Vec<f64> {
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(seed);
    use rand::Rng;
    (0..len).map(|_| (rng.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0).collect()
}

fn synthetic_field(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(seed);
    use rand::Rng;
    (0..len).map(|_| (rng.next_u64() >> 3) % P).collect()
}

#[test]
#[ignore]
fn profile_crypto_and_serialization_30b_pass() {
    // One width=3 speculative pass of Qwen3-30B-A3B (48 layers + lm_head):
    //   qkv:     48 rounds, in = 3*2048 = 6144,   out = 3*5120  = 15360
    //   o:       48 rounds, in = 3*4096 = 12288,  out = 3*2048  = 6144
    //   gu:      48 rounds, in = 3*2048 = 6144,   out = 3*12288 = 36864
    //   down:    48 rounds, in = 3*6144 = 18432,  out = 3*2048  = 6144
    //   lm_head:  1 round,  in = 3*2048 = 6144,   out = 3*151936 = 455808
    // Total elements per pass:
    //   in  = 48*(6144+12288+6144+18432) + 6144  = 2,070,528
    //   out = 48*(15360+6144+36864+6144) + 455808 = 3,551,232
    // Compact k=51, c=4 (w=55 bits, 3 parties):
    //   bytes_down_per_pass ≈ 3 * 3,551,232 * 55 / 8 ≈ 73.2 MB (12 passes / 32 tok => 27.5 MB/tok)
    //   bytes_up_per_pass   ≈ 1 * 2,070,528 * 61 / 8 ≈ 15.8 MB (12 passes / 32 tok => 5.9 MB/tok)
    // Scale factor from 1 pass to per-token (at 2.67 tok/pass): divide by 2.667.
    let tok_per_pass = 32.0 / 12.0;

    let in_shapes: &[(&str, usize, usize)] = &[
        ("qkv", 48, 3 * 2048),
        ("o", 48, 3 * 4096),
        ("gu", 48, 3 * 2048),
        ("down", 48, 3 * 6144),
        ("lm_head", 1, 3 * 2048),
    ];
    let out_shapes: &[(&str, usize, usize)] = &[
        ("qkv", 48, 3 * 5120),
        ("o", 48, 3 * 2048),
        ("gu", 48, 3 * 12288),
        ("down", 48, 3 * 2048),
        ("lm_head", 1, 3 * 151936),
    ];

    // 1. Encode f64 -> F_P (hoisted scale)
    let xs_down = synthetic_f64(3 * 6144, 1);
    let scale27 = 2f64.powi(27);
    let t0 = Instant::now();
    let mut sink = 0u64;
    for &(_, rounds, len) in in_shapes {
        let src = &xs_down[..len];
        for _ in 0..rounds {
            let mut v = Vec::with_capacity(len);
            for &x in src {
                v.push(ss::encode_scaled(x, scale27));
            }
            sink ^= v[0];
        }
    }
    let encode_s = t0.elapsed().as_secs_f64();

    // 2. Decode F_P -> f64 (per-row pow2_f64)
    let ys_lm = synthetic_field(3 * 151936, 2);
    let rfs: Vec<i32> = (0..151936).map(|i| 14 + (i % 5) as i32).collect();
    let t0 = Instant::now();
    let mut fsink = 0.0f64;
    for &(_, rounds, len) in out_shapes {
        let src = &ys_lm[..len];
        let rows = len / 3;
        for _ in 0..rounds {
            let mut out = Vec::with_capacity(len);
            for t in 0..3 {
                let sl = &src[t * rows..(t + 1) * rows];
                for r in 0..rows {
                    let e = -(27 + rfs[r]);
                    let sc = f64::from_bits(((e + 1023) as u64) << 52);
                    out.push(to_signed(sl[r]) as f64 * sc);
                }
            }
            fsink += out[0];
        }
    }
    let decode_s = t0.elapsed().as_secs_f64();

    // 3. make_seeded_shamir (t=2, n=3)
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(3);
    let t0 = Instant::now();
    for &(_, rounds, len) in in_shapes {
        let src = &ys_lm[..len];
        for _ in 0..rounds {
            let (seeds, full) = make_seeded_shamir(&mut rng, src, 3, 2);
            sink ^= full[0][0] ^ seeds[0][0] as u64;
        }
    }
    let shamir_s = t0.elapsed().as_secs_f64();

    // 4. expand_seed (worker side, 2 parties per round)
    let sd = [7u8; 32];
    let t0 = Instant::now();
    for &(_, rounds, len) in in_shapes {
        for _ in 0..rounds {
            let v = expand_seed(sd, len);
            sink ^= v[0];
        }
    }
    let expand_1p_s = t0.elapsed().as_secs_f64();

    // 5. pack_fixed(61) up + BLAKE3 hash up (1 full party)
    let t0 = Instant::now();
    let mut packed_up_samples = Vec::new();
    for &(_, rounds, len) in in_shapes {
        let src = &ys_lm[..len];
        let mut last = Vec::new();
        for _ in 0..rounds {
            last = pack_fixed(src, 61);
            sink ^= last[0] as u64;
        }
        packed_up_samples.push((rounds, last));
    }
    let pack_up_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for (rounds, buf) in &packed_up_samples {
        for _ in 0..*rounds {
            let d = latent0_registry::round_digest_str(buf);
            sink ^= d.as_bytes()[0] as u64;
        }
    }
    let hash_up_s = t0.elapsed().as_secs_f64();

    // 6. compact_encode (1 worker), unpack_fixed (3 parties), compact_decode (3 parties), BLAKE3 down (3 parties)
    let (k, c) = (51u32, compact_high_bits(3));
    let w = k + c;
    let lam = lagrange_at_zero(&[0, 1, 2]);
    let mut packed_down_samples: Vec<(usize, usize, Vec<Vec<u8>>)> = Vec::new();
    let t0 = Instant::now();
    for &(_, rounds, len) in out_shapes {
        let src = &ys_lm[..len];
        let mut sample = Vec::new();
        for _ in 0..rounds {
            sample = compact_encode(src, lam[0], k, c);
            sink ^= sample[0] as u64;
        }
        packed_down_samples.push((rounds, len, vec![sample.clone(), sample.clone(), sample]));
    }
    let compact_enc_1w_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut unpacked_samples: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
    for (rounds, len, bufs) in &packed_down_samples {
        let mut sample_u = Vec::new();
        for _ in 0..*rounds {
            let mut reps = Vec::with_capacity(3);
            for b in bufs {
                reps.push(unpack_fixed(b, w, *len).unwrap());
            }
            sink ^= reps[0][0];
            sample_u = reps;
        }
        unpacked_samples.push((*rounds, sample_u));
    }
    let unpack_3p_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for (rounds, reps) in &unpacked_samples {
        for _ in 0..*rounds {
            let dec = compact_decode(reps, k, c).unwrap();
            sink ^= dec[0];
        }
    }
    let compact_dec_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for (rounds, len, bufs) in &packed_down_samples {
        let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
        for _ in 0..*rounds {
            let dec = compact_decode_packed(&refs, k, c, *len).unwrap();
            sink ^= dec[0];
        }
    }
    let fused_unpack_dec_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for (rounds, len, bufs) in &packed_down_samples {
        let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
        for _ in 0..*rounds {
            if *len >= 16384 {
                use rayon::prelude::*;
                let wu = w as usize;
                let chunk_bytes = 512 * wu;
                let mut out = vec![0u64; *len];
                out.par_chunks_mut(4096).enumerate().for_each(|(ci, dst)| {
                    let boff = ci * chunk_bytes;
                    let bn = (dst.len() * wu).div_ceil(8);
                    let subs: Vec<&[u8]> = refs.iter().map(|s| &s[boff..boff + bn]).collect();
                    latent0_field::compact_decode_packed_into(&subs, k, c, dst).unwrap();
                });
                sink ^= out[0];
            } else {
                let dec = compact_decode_packed(&refs, k, c, *len).unwrap();
                sink ^= dec[0];
            }
        }
    }
    let fused_par_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for (rounds, _, bufs) in &packed_down_samples {
        for _ in 0..*rounds {
            for b in bufs {
                let d = latent0_registry::round_digest_str(b);
                sink ^= d.as_bytes()[0] as u64;
            }
        }
    }
    let hash_down_3p_s = t0.elapsed().as_secs_f64();

    // 7. Noise NK SecureWriter encrypt + SecureReader decrypt over 1 pass of wire traffic
    //    (up: 15.8 MB, down: 73.2 MB across 3 streams)
    let id = channel::generate_identity().unwrap();
    let (mut c_rd, mut s_wr) = (Vec::<u8>::new(), Vec::<u8>::new());
    let mut hs_c = snow::Builder::new(channel::PATTERN.parse().unwrap())
        .remote_public_key(&id.public)
        .build_initiator()
        .unwrap();
    let mut hs_s = snow::Builder::new(channel::PATTERN.parse().unwrap())
        .local_private_key(&id.private)
        .build_responder()
        .unwrap();
    let mut m1 = vec![0u8; 1024];
    let n1 = hs_c.write_message(&[], &mut m1).unwrap();
    let mut tmp = vec![0u8; 1024];
    hs_s.read_message(&m1[..n1], &mut tmp).unwrap();
    let n2 = hs_s.write_message(&[], &mut m1).unwrap();
    hs_c.read_message(&m1[..n2], &mut tmp).unwrap();
    let st_c = std::sync::Arc::new(hs_c.into_stateless_transport_mode().unwrap());
    let st_s = std::sync::Arc::new(hs_s.into_stateless_transport_mode().unwrap());
    let _ = (&mut c_rd, &mut s_wr);

    let mut enc_down_bufs: Vec<Vec<u8>> = Vec::with_capacity(packed_down_samples.len());
    let mut sw = channel::SecureWriter::new(std::io::sink(), st_s.clone());
    // Encrypt 1 pass of down traffic (3 parties) into sink (zero Vec growth noise)
    let t0 = Instant::now();
    for (rounds, _, bufs) in &packed_down_samples {
        for _ in 0..*rounds {
            for b in bufs {
                sw.write_all(b).unwrap();
                sw.flush().unwrap();
            }
        }
    }
    let noise_enc_down_3p_s = t0.elapsed().as_secs_f64();
    let _ = &mut enc_down_bufs;

    // Measure Noise decrypt on the exact down traffic
    let mut sw2 = channel::SecureWriter::new(Vec::<u8>::new(), st_c.clone());
    // Build fresh pair for clean nonce 0 decrypt test
    let mut hs_c = snow::Builder::new(channel::PATTERN.parse().unwrap())
        .remote_public_key(&id.public)
        .build_initiator()
        .unwrap();
    let mut hs_s = snow::Builder::new(channel::PATTERN.parse().unwrap())
        .local_private_key(&id.private)
        .build_responder()
        .unwrap();
    let n1 = hs_c.write_message(&[], &mut m1).unwrap();
    hs_s.read_message(&m1[..n1], &mut tmp).unwrap();
    let n2 = hs_s.write_message(&[], &mut m1).unwrap();
    hs_c.read_message(&m1[..n2], &mut tmp).unwrap();
    let st_c2 = std::sync::Arc::new(hs_c.into_stateless_transport_mode().unwrap());
    let st_s2 = std::sync::Arc::new(hs_s.into_stateless_transport_mode().unwrap());
    let _ = &mut sw2;

    let mut ct_stream = Vec::<u8>::new();
    {
        let mut w = channel::SecureWriter::new(&mut ct_stream, st_s2);
        for (rounds, _, bufs) in &packed_down_samples {
            for _ in 0..*rounds {
                for b in bufs {
                    w.write_all(b).unwrap();
                    w.flush().unwrap();
                }
            }
        }
    }
    let total_plain_down: usize = packed_down_samples.iter().map(|(r, _, bs)| r * bs.iter().map(|b| b.len()).sum::<usize>()).sum();
    let mut out_buf = vec![0u8; 4 * 1024 * 1024];
    let t0 = Instant::now();
    {
        let mut r = channel::SecureReader::new(std::io::Cursor::new(&ct_stream), st_c2);
        let mut rem = total_plain_down;
        while rem > 0 {
            let take = rem.min(out_buf.len());
            r.read_exact(&mut out_buf[..take]).unwrap();
            rem -= take;
        }
    }
    let noise_dec_down_3p_s = t0.elapsed().as_secs_f64();

    // Compare hardware AES-256-GCM (Noise_NK_25519_AESGCM_BLAKE2s) encrypt & decrypt on exact same 73 MB!
    let aes_pat = "Noise_NK_25519_AESGCM_BLAKE2s";
    let mut hs_ac = snow::Builder::new(aes_pat.parse().unwrap())
        .remote_public_key(&id.public)
        .build_initiator()
        .unwrap();
    let mut hs_as = snow::Builder::new(aes_pat.parse().unwrap())
        .local_private_key(&id.private)
        .build_responder()
        .unwrap();
    let n1 = hs_ac.write_message(&[], &mut m1).unwrap();
    hs_as.read_message(&m1[..n1], &mut tmp).unwrap();
    let n2 = hs_as.write_message(&[], &mut m1).unwrap();
    hs_ac.read_message(&m1[..n2], &mut tmp).unwrap();
    let st_ac = std::sync::Arc::new(hs_ac.into_stateless_transport_mode().unwrap());
    let st_as = std::sync::Arc::new(hs_as.into_stateless_transport_mode().unwrap());
    let mut ct_aes = Vec::<u8>::with_capacity(ct_stream.len());
    let t0 = Instant::now();
    {
        let mut w = channel::SecureWriter::new(&mut ct_aes, st_as);
        for (rounds, _, bufs) in &packed_down_samples {
            for _ in 0..*rounds {
                for b in bufs {
                    w.write_all(b).unwrap();
                    w.flush().unwrap();
                }
            }
        }
    }
    let aes_enc_down_3p_s = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    {
        let mut r = channel::SecureReader::new(std::io::Cursor::new(&ct_aes), st_ac);
        let mut rem = total_plain_down;
        while rem > 0 {
            let take = rem.min(out_buf.len());
            r.read_exact(&mut out_buf[..take]).unwrap();
            rem -= take;
        }
    }
    let aes_dec_down_3p_s = t0.elapsed().as_secs_f64();

    // 8. Receipt sign + verify (193 rounds * 3 parties = 579 receipts/pass)
    let tmpdir = std::env::temp_dir().join(format!("l0-prof-rcpt-{}", std::process::id()));
    let wid = latent0_verify::load_or_create_identity(&tmpdir).unwrap();
    let rcpt = latent0_verify::Receipt {
        schema: "latent0.receipt.v1".into(),
        protocol: latent0_registry::PROTOCOL.into(),
        job_id: "job-1234567890abcdef".into(),
        attempt_id: "42".into(),
        worker_id: wid.id.clone(),
        model_digest: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        execution_plan_digest: "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".into(),
        weight_shard_digests: vec!["sha256:1111111111111111111111111111111111111111111111111111111111111111".into()],
        input_checkpoint_digest: "blake3:2222222222222222222222222222222222222222222222222222222222222222".into(),
        output_checkpoint_digest: "blake3:3333333333333333333333333333333333333333333333333333333333333333".into(),
        operation: "layers.0.gu[token_rows=3x16]".into(),
        partition: "slot 0 piece 0..49".into(),
        request_index: 42,
        nonce: "00112233445566778899aabbccddeeff".into(),
        status: "completed".into(),
    };
    let n_rcpts = 193 * 3;
    let mut signed = Vec::new();
    let t0 = Instant::now();
    for _ in 0..n_rcpts {
        signed = latent0_verify::sign_receipt(&wid, rcpt.clone()).unwrap();
    }
    let sign_3p_s = t0.elapsed().as_secs_f64();
    let exp = latent0_verify::Expect {
        worker_key: &wid.key,
        job_id: &rcpt.job_id,
        attempt_id: &rcpt.attempt_id,
        model_digest: &rcpt.model_digest,
        plan_digest: &rcpt.execution_plan_digest,
        shard_digests: &rcpt.weight_shard_digests,
        input_digest: &rcpt.input_checkpoint_digest,
        output_digest: &rcpt.output_checkpoint_digest,
        operation: &rcpt.operation,
        nonce: &rcpt.nonce,
        statuses: &["completed", "fetched"],
    };
    let t0 = Instant::now();
    for _ in 0..n_rcpts {
        let _ = latent0_verify::verify_receipt(&signed, &exp).unwrap();
    }
    let verify_3p_s = t0.elapsed().as_secs_f64();
    let _ = std::fs::remove_dir_all(&tmpdir);

    println!("\n=== Priority 1 Micro-Profile: 1 width=3 Pass (Qwen3-30B-A3B Sparse MoE, 193 rounds) ===");
    println!("(Divide by {tok_per_pass:.3} tok/pass for ms/tok equivalents; 1-thread CPU times)");
    let rows = [
        ("encode (f64 -> F_P)", encode_s),
        ("decode (F_P -> f64)", decode_s),
        ("make_seeded_shamir (t=2,n=3)", shamir_s),
        ("expand_seed (1 worker)", expand_1p_s),
        ("pack_fixed(61) up (1 full party)", pack_up_s),
        ("blake3 hash up (1 full party)", hash_up_s),
        ("compact_encode down (1 worker)", compact_enc_1w_s),
        ("unpack_fixed(55) down (3 parties)", unpack_3p_s),
        ("compact_decode (3 parties)", compact_dec_s),
        ("FUSED compact_decode_packed (1t)", fused_unpack_dec_s),
        ("FUSED compact_decode_packed (par)", fused_par_s),
        ("blake3 hash down (3 parties)", hash_down_3p_s),
        ("Noise ChaChaPoly enc (3p, 73MB)", noise_enc_down_3p_s),
        ("Noise ChaChaPoly dec (3p, 73MB)", noise_dec_down_3p_s),
        ("Noise AES-256-GCM enc (3p, 73MB)", aes_enc_down_3p_s),
        ("Noise AES-256-GCM dec (3p, 73MB)", aes_dec_down_3p_s),
        ("receipt sign (579 receipts, 3p)", sign_3p_s),
        ("receipt verify (579 receipts, 3p)", verify_3p_s),
    ];
    for (name, s) in rows {
        println!(
            "  {name:<36} {:7.2} ms/pass   ({:6.2} ms/tok)",
            s * 1e3,
            s * 1e3 / tok_per_pass
        );
    }
    println!("  (sink={sink}, fsink={fsink:.3e}, total_plain_down={:.2} MB)", total_plain_down as f64 / 1e6);
}
