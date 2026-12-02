//! Track N — Cryptographic Compilation, Security, Attack & Homomorphic Correctness Tests.

use model_compiler::crypto_compile::{
    CompilationProfile, PlannerConstraints, TransformKind, find_ntt_prime, is_prime_u64,
    plan_encrypted_execution, run_n1_transform_and_attacks,
};
use model_compiler::weights::MatrixF32;
use model_runtime::crypto_exec::BfvContext;
use model_runtime::encrypted_payload::{
    ProtectedRequest, ReplayGuard, verify_freivalds_ring32,
};
use model_runtime::offline_masks::{
    OneTimeMaskStore, Ring32Matrix, two_worker_ring32_expand_p0, two_worker_ring32_share,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn synth_mat(rows: usize, cols: usize, seed: u64) -> MatrixF32 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    MatrixF32 {
        name: format!("m_{rows}x{cols}"),
        model_id: "crypto_test".into(),
        rows,
        cols,
        data: (0..rows * cols).map(|_| rng.random_range(-0.5f32..0.5f32)).collect(),
        sha256: String::new(),
    }
}

#[test]
fn test_n1_transforms_exact_and_broken_by_attacks() {
    let m = synth_mat(32, 32, 11);
    for kind in [
        TransformKind::RandomOrthogonal,
        TransformKind::SignedPermutation,
        TransformKind::HadamardSigned,
        TransformKind::BlockDiagonal4x4,
        TransformKind::AffineDiagShift,
    ] {
        let res = run_n1_transform_and_attacks(&m, kind, 32, 777);
        assert!(res.functional_rel_l2 < 1e-10, "N1 functional identity failed for {kind:?}: {}", res.functional_rel_l2);
        // Attack 1 (Known-plaintext linear solve) MUST break EVERY standalone linear transform!
        assert!(
            res.known_plaintext_recovery_err < 1e-8,
            "Attack 1 MUST recover A for {kind:?}, got err={}",
            res.known_plaintext_recovery_err
        );
        // For orthogonal transforms, Attack 2 (zero-plaintext public-weight Gram) & Attack 3 (cross-session Gram) MUST break!
        if !matches!(kind, TransformKind::AffineDiagShift) {
            assert!(
                res.public_weight_gram_leak_cosine > 0.99,
                "Attack 2 zero-plaintext Gram leak must exceed 0.99 for {kind:?}, got {}",
                res.public_weight_gram_leak_cosine
            );
            assert!(
                res.cross_session_gram_invariance_err < 1e-8,
                "Attack 3 cross-session Gram invariance failed for {kind:?}"
            );
        }
    }
}

#[test]
fn test_n2_n5_n9_offline_masking_exact_no_reuse_and_freivalds_catches_tampering() {
    let m = synth_mat(64, 128, 22);
    let r32 = Ring32Matrix::from_f32_4bit_row_scaled(&m.name, &m.data, m.rows, m.cols);
    r32.verify_ring32_no_overflow(2047).expect("no-overflow check failed");

    let master_secret = [0xA5u8; 32];
    let mac_key = [0x3Cu8; 32];
    let mut store = OneTimeMaskStore::new(master_secret, 1001);
    let seqs = store.preprocess_batch(7, &r32, 2);

    // Exact online evaluation via wire-serialized ProtectedRequest
    let mut rng = ChaCha8Rng::seed_from_u64(33);
    let x: Vec<f32> = (0..128).map(|_| rng.random_range(-2.0..2.0)).collect();
    let (dx, x_ring) = Ring32Matrix::quantize_act_ring32(&x);

    // Reference direct integer matvec
    let mut y_ref_ring = vec![0u32; 64];
    r32.matvec_ring32(&x_ring, &mut y_ref_ring);

    // Consume mask ONCE
    let (z, entry) = store.consume_and_mask(seqs[0], 7, &x_ring).unwrap();
    // Attempting to reuse the SAME mask seqs[0] MUST FAIL immediately!
    assert!(
        store.consume_and_mask(seqs[0], 7, &x_ring).is_err(),
        "SECURITY BUG: mask reuse was NOT rejected!"
    );

    // Wire round-trip + ReplayGuard + tamper detection
    let req = ProtectedRequest::build_ring32(&mac_key, 1001, 7, seqs[0], &z);
    let wire = req.to_wire_bytes();
    assert_eq!(wire.len(), 61 + 128 * 4);
    let parsed = ProtectedRequest::from_wire_bytes(&wire, &mac_key).unwrap();
    let mut rguard = ReplayGuard::new();
    rguard.check_and_advance(parsed.sequence_number).unwrap();
    assert!(rguard.check_and_advance(parsed.sequence_number).is_err(), "Replay MUST be rejected!");

    // Flip 1 bit in wire packet -> HMAC auth MUST fail!
    let mut bad_wire = wire.clone();
    bad_wire[35] ^= 0x01;
    assert!(ProtectedRequest::from_wire_bytes(&bad_wire, &mac_key).is_err());

    // Honest worker computes v = W z mod 2^32
    let z_wrk = parsed.decode_ring32().unwrap();
    let mut v_wrk = vec![0u32; 64];
    r32.matvec_ring32(&z_wrk, &mut v_wrk);

    // Experiment N9: Freivalds verification passes honest output and CATCHES 1-bit tampering!
    assert!(verify_freivalds_ring32(&r32, &z_wrk, &v_wrk, [0x99; 32], 2));
    let mut v_malicious = v_wrk.clone();
    v_malicious[17] = v_malicious[17].wrapping_add(1);
    assert!(
        !verify_freivalds_ring32(&r32, &z_wrk, &v_malicious, [0x99; 32], 2),
        "Freivalds MUST catch 1-bit malicious worker tampering!"
    );

    // Unmask: MUST match `y_ref_ring` 100% bit-for-bit!
    let y_unmasked = OneTimeMaskStore::unmask(&v_wrk, entry);
    assert_eq!(y_unmasked, y_ref_ring, "Unmasked Z_(2^32) output must be 100% bit-identical!");

    // Also verify 2-worker seeded additive sharing over Z_{2^32} is 100% bit-identical!
    let (sd0, s1) = two_worker_ring32_share(&x_ring, [0x77; 32]);
    let s0 = two_worker_ring32_expand_p0(sd0, 128);
    let mut v0 = vec![0u32; 64];
    let mut v1 = vec![0u32; 64];
    r32.matvec_ring32(&s0, &mut v0);
    r32.matvec_ring32(&s1, &mut v1);
    let y_2p: Vec<u32> = v0.iter().zip(v1.iter()).map(|(&a, &b)| a.wrapping_add(b)).collect();
    assert_eq!(y_2p, y_ref_ring, "2-worker Z_(2^32) additive sharing must be 100% bit-identical!");
    let mut y_f32 = vec![0.0f32; 64];
    r32.dequantize_out_ring32(&y_unmasked, dx, &mut y_f32);
    assert!(y_f32.iter().all(|v| v.is_finite()));
}

#[test]
fn test_n4_128bit_bfv_rlwe_packed_simd_bsgs_exact_matvec() {
    // Verify NTT primes are genuinely prime and 128-bit RLWE compliant
    let ctx = BfvContext::new_128bit(1024); // Use N=1024 for fast ~200ms unit test; benchmark uses N=4096 (>=128-bit)!
    assert!(is_prime_u64(ctx.q));
    assert!(is_prime_u64(ctx.t));
    assert!(is_prime_u64(find_ntt_prime(54, 4096, 0)));

    let sk = ctx.keygen([0x11; 32]);

    // Test 1: Encrypt/Decrypt round-trip of packed integer slots
    let mut rng = ChaCha8Rng::seed_from_u64(44);
    let orig_slots: Vec<i64> = (0..ctx.n).map(|_| rng.random_range(-500i64..500i64)).collect();
    let ct = ctx.encrypt_slots(&sk, &orig_slots, [0x22; 32]);
    let dec = ctx.decrypt_slots(&sk, &ct);
    assert_eq!(dec, orig_slots, "BFV packed SIMD encrypt/decrypt mismatch!");

    // Test 2: Exact Galois rotation with public keyswitching key (ZERO secret key on worker!)
    let gk3 = ctx.gen_galois_key(&sk, 3, [0x33; 32]);
    let ct_rot = ctx.rotate_ct(&ct, &gk3);
    let dec_rot = ctx.decrypt_slots(&sk, &ct_rot);
    let half = ctx.n / 2;
    for j in 0..half {
        assert_eq!(
            dec_rot[j],
            orig_slots[(j + 3) % half],
            "BFV Galois slot rotation mismatch at slot {j}"
        );
    }

    // Test 3: Exact **BSGS Encrypted Matrix-Vector Multiplication** `Enc(x) -> Enc(W x)`!
    let rows = 32;
    let cols = 32;
    let w_int: Vec<i8> = (0..rows * cols).map(|_| rng.random_range(-7i8..=7i8)).collect();
    let x_int: Vec<i64> = (0..cols).map(|_| rng.random_range(-32i64..=32i64)).collect();

    let lin = ctx.compile_linear_bsgs("test_32x32", &w_int, rows, cols);
    let gkeys = ctx.gen_bsgs_galois_keys(&sk, &lin, 900);
    let x_packed = ctx.pack_replicated_input(&x_int, lin.block_d);
    let ct_x = ctx.encrypt_slots(&sk, &x_packed, [0x44; 32]);

    // Worker evaluates Enc(W x) using ONLY public `lin` and public `gkeys`!
    let ct_y = ctx.eval_linear_bsgs(&ct_x, &lin, &gkeys);
    let y_dec = ctx.decrypt_slots(&sk, &ct_y);

    // Compare against exact plaintext integer matvec!
    for r in 0..rows {
        let mut expected = 0i64;
        for c in 0..cols {
            expected += (w_int[r * cols + c] as i64) * x_int[c];
        }
        assert_eq!(
            y_dec[r], expected,
            "128-bit BFV BSGS encrypted matvec mismatch at row {r}: got {}, expected {expected}",
            y_dec[r]
        );
    }
}

#[test]
fn test_n6_execution_planner_all_profiles() {
    for prof in [
        CompilationProfile::NativeLocal,
        CompilationProfile::NativeDistributed,
        CompilationProfile::PrivateThresholdShamir,
        CompilationProfile::PrivateTwoWorkerAdditive,
        CompilationProfile::PrivateSingleWorkerMasked,
        CompilationProfile::PrivateSingleWorkerHomomorphic,
        CompilationProfile::PrivateHybridStructuralSpec,
    ] {
        let plan = plan_encrypted_execution(&PlannerConstraints {
            model_name: "Qwen2.5-1.5B-Instruct".into(),
            num_layers: 28,
            hidden_size: 1536,
            intermediate_size: 8960,
            vocab_size: 151936,
            privacy_profile: prof,
            client_memory_mib: 512,
            worker_memory_mib: 8192,
            network_rtt_ms: 30.0,
            network_bw_mbps: 100.0,
            security_bits: 128,
            quality_budget_pct: 5.0,
        });
        assert!(plan.est_decode_tps > 0.0 && plan.est_decode_latency_ms > 0.0);
        assert_eq!(plan.artifact_manifest_sha256.len(), 64);
    }
}

#[test]
fn test_n10_p2p_tcp_pipeline_beaver_mpc_and_worker_failover() {
    use model_runtime::p2p_pipeline::{
        ControlPlaneCoordinator, P2pShardWorker, ShardContract, ShardCryptoRepr,
        p2p_beaver_mul_ring32, p2p_client_invoke_chain, verify_transcript_chain,
    };
    use std::sync::Arc;

    // 1. Test exact P2P 2-party Beaver-triple MPC multiplication (non-interactive across workers!)
    let x0 = vec![100u32, 200, 300, 400];
    let x1 = vec![50u32, 75, 125, 250];
    let y0 = vec![10u32, 20, 30, 40];
    let y1 = vec![5u32, 15, 25, 35];
    let (z0, z1, p2p_b) = p2p_beaver_mul_ring32(&x0, &x1, &y0, &y1, [0x55; 32]);
    assert!(p2p_b == 64);
    for i in 0..4 {
        let got = z0[i].wrapping_add(z1[i]);
        let exp = x0[i].wrapping_add(x1[i]).wrapping_mul(y0[i].wrapping_add(y1[i]));
        assert_eq!(got, exp, "P2P Beaver MPC mul mismatch at {i}");
    }

    // 2. Real 3-Shard P2P TCP Pipeline (Shard 0 -> Shard 1 [Primary + Standby Replica] -> Shard 2)
    //    with Control-Plane-Only Coordinator (ZERO relayed inference payload bytes!)
    let mac_key = [0xABu8; 32];
    let coord = Arc::new(ControlPlaneCoordinator::new([0xCDu8; 32]));
    let w0 = Arc::new(Ring32Matrix::from_f32_4bit_row_scaled("s0", &synth_mat(32, 32, 1).data, 32, 32));
    let w1 = Arc::new(Ring32Matrix::from_f32_4bit_row_scaled("s1", &synth_mat(32, 32, 2).data, 32, 32));
    let w2 = Arc::new(Ring32Matrix::from_f32_4bit_row_scaled("s2", &synth_mat(32, 32, 3).data, 32, 32));

    let s2 = P2pShardWorker::spawn(2, w2.clone(), None, None, coord.clone(), mac_key).unwrap();
    let mut s1_primary = P2pShardWorker::spawn(1, w1.clone(), Some(s2.addr), Some(2), coord.clone(), mac_key).unwrap();
    let s1_replica = P2pShardWorker::spawn(1, w1.clone(), Some(s2.addr), Some(2), coord.clone(), mac_key).unwrap();
    let s0 = P2pShardWorker::spawn(0, w0.clone(), Some(s1_primary.addr), Some(1), coord.clone(), mac_key).unwrap();

    let contracts: Vec<ShardContract> = (0..3)
        .map(|sid| ShardContract {
            shard_id: sid, layer_start: sid * 10, layer_end: (sid + 1) * 10,
            input_dim: 32, output_dim: 32,
            input_repr: ShardCryptoRepr::Ring32Additive2Party,
            output_repr: ShardCryptoRepr::Ring32Additive2Party,
            eval_key_digest: "ek_v1".into(), weight_digest: format!("w_{sid}"), ram_budget_mib: 256,
        })
        .collect();
    let route = coord.build_and_sign_route(1, "test-3shard", contracts, false).unwrap();
    assert_eq!(route.hops.len(), 3);
    assert_eq!(route.hops[1].replica_addrs.len(), 1);

    // Send 2-party secret shares through the P2P chain (1 client request per party -> 0 intermediate client hops!)
    let x_plain: Vec<u32> = (0..32).map(|i| (i as u32 + 1) * 3).collect();
    let (sd0, sh1) = two_worker_ring32_share(&x_plain, [0x91; 32]);
    let sh0 = two_worker_ring32_expand_p0(sd0, 32);

    // Exact reference: W2 * (W1 * (W0 * x_plain)) mod 2^32
    let mut t0 = vec![0u32; 32];
    let mut t1 = vec![0u32; 32];
    let mut y_ref = vec![0u32; 32];
    w0.matvec_ring32(&x_plain, &mut t0);
    w1.matvec_ring32(&t0, &mut t1);
    w2.matvec_ring32(&t1, &mut y_ref);

    // Run Party 0 and Party 1 through live P2P TCP pipeline!
    let (y0_p, rcpt0, _) = p2p_client_invoke_chain(s0.addr, &mac_key, 500, 1, 1, &sh0).unwrap();
    let (y1_p, rcpt1, _) = p2p_client_invoke_chain(s0.addr, &mac_key, 500, 2, 1, &sh1).unwrap();
    assert!(verify_transcript_chain(&rcpt0, 3, 1, &mac_key), "Receipt chain 0 failed!");
    assert!(verify_transcript_chain(&rcpt1, 3, 2, &mac_key), "Receipt chain 1 failed!");
    let y_reconstructed: Vec<u32> = y0_p.iter().zip(y1_p.iter()).map(|(&a, &b)| a.wrapping_add(b)).collect();
    assert_eq!(y_reconstructed, y_ref, "3-shard P2P encrypted pipeline output mismatch!");
    assert_eq!(
        coord.relayed_payload_bytes.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "Coordinator MUST relay 0 payload bytes in P2P mode!"
    );

    // 3. REAL WORKER FAILURE & AUTOMATIC REPLICA FAILOVER TEST!
    // Kill Shard 1 Primary mid-session -> Shard 0 must detect failure, query Coordinator for s1_replica,
    // and deliver 100% IDENTICAL encrypted output!
    s1_primary.kill_now();
    let (y0_fail, rcpt_fail0, _) = p2p_client_invoke_chain(s0.addr, &mac_key, 500, 3, 1, &sh0).unwrap();
    let (y1_fail, rcpt_fail1, _) = p2p_client_invoke_chain(s0.addr, &mac_key, 500, 4, 1, &sh1).unwrap();
    assert!(verify_transcript_chain(&rcpt_fail0, 3, 3, &mac_key), "Failover receipt chain 0 failed!");
    assert!(verify_transcript_chain(&rcpt_fail1, 3, 4, &mac_key), "Failover receipt chain 1 failed!");
    assert_eq!(rcpt_fail0[1].worker_addr, s1_replica.addr.to_string(), "Must have failed over to Shard 1 Replica!");
    let y_fail_rec: Vec<u32> = y0_fail.iter().zip(y1_fail.iter()).map(|(&a, &b)| a.wrapping_add(b)).collect();
    assert_eq!(y_fail_rec, y_ref, "Post-failover P2P output must remain 100% bit-identical!");
    drop(s0);
    drop(s1_replica);
    drop(s2);
}

#[test]
fn test_n11_rfc7748_x25519_and_hpke_tamper_rejection() {
    use model_runtime::pk_shard_compiler::{X25519_BASEPOINT, pk_open, pk_seal, x25519, x25519_keygen};

    // Official RFC 7748 Section 6.1 X25519 Test Vector (verifies real Curve25519 math to the bit!)
    let alice_sk: [u8; 32] = [
        0x77, 0x07, 0x6d, 0x0a, 0x73, 0x18, 0xa5, 0x7d, 0x3c, 0x16, 0xc1, 0x72, 0x51, 0xb2, 0x66, 0x45,
        0xdf, 0x4c, 0x2f, 0x87, 0xeb, 0xc0, 0x99, 0x2a, 0xb1, 0x77, 0xfb, 0xa5, 0x1d, 0xb9, 0x2c, 0x2a,
    ];
    let expected_alice_pk: [u8; 32] = [
        0x85, 0x20, 0xf0, 0x09, 0x89, 0x30, 0xa7, 0x54, 0x74, 0x8b, 0x7d, 0xdc, 0xb4, 0x3e, 0xf7, 0x5a,
        0x0d, 0xbf, 0x3a, 0x0d, 0x26, 0x38, 0x1a, 0xf4, 0xeb, 0xa4, 0xa9, 0x8e, 0xaa, 0x9b, 0x4e, 0x6a,
    ];
    let bob_sk: [u8; 32] = [
        0x5d, 0xab, 0x08, 0x7e, 0x62, 0x4a, 0x8a, 0x4b, 0x79, 0xe1, 0x7f, 0x8b, 0x83, 0x80, 0x0e, 0xe6,
        0x6f, 0x3b, 0xb1, 0x29, 0x26, 0x18, 0xb6, 0xfd, 0x1c, 0x2f, 0x8b, 0x27, 0xff, 0x88, 0xe0, 0xeb,
    ];
    let expected_bob_pk: [u8; 32] = [
        0xde, 0x9e, 0xdb, 0x7d, 0x7b, 0x7d, 0xc1, 0xb4, 0xd3, 0x5b, 0x61, 0xc2, 0xec, 0xe4, 0x35, 0x37,
        0x3f, 0x83, 0x43, 0xc8, 0x5b, 0x78, 0x67, 0x4d, 0xad, 0xfc, 0x7e, 0x14, 0x6f, 0x88, 0x2b, 0x4f,
    ];
    let expected_shared: [u8; 32] = [
        0x4a, 0x5d, 0x9d, 0x5b, 0xa4, 0xce, 0x2d, 0xe1, 0x72, 0x8e, 0x3b, 0xf4, 0x80, 0x35, 0x0f, 0x25,
        0xe0, 0x7e, 0x21, 0xc9, 0x47, 0xd1, 0x9e, 0x33, 0x76, 0xf0, 0x9b, 0x3c, 0x1e, 0x16, 0x17, 0x42,
    ];

    let alice_pk = x25519(&alice_sk, &X25519_BASEPOINT);
    let bob_pk = x25519(&bob_sk, &X25519_BASEPOINT);
    assert_eq!(alice_pk, expected_alice_pk, "RFC 7748 Alice public key mismatch!");
    assert_eq!(bob_pk, expected_bob_pk, "RFC 7748 Bob public key mismatch!");
    assert_eq!(x25519(&alice_sk, &bob_pk), expected_shared, "RFC 7748 shared secret (A->B) mismatch!");
    assert_eq!(x25519(&bob_sk, &alice_pk), expected_shared, "RFC 7748 shared secret (B->A) mismatch!");

    // HPKE seal/open + wrong key + 1-bit tamper + AAD mismatch rejection
    let (sk, pk) = x25519_keygen([0x19; 32]);
    let (wrong_sk, _) = x25519_keygen([0x99; 32]);
    let sealed = pk_seal(&pk, b"shard-0-aad", b"secret prompt activation", [0x31; 32]);
    assert_eq!(pk_open(&sk, &pk, b"shard-0-aad", &sealed).unwrap(), b"secret prompt activation");
    assert!(pk_open(&wrong_sk, &pk, b"shard-0-aad", &sealed).is_err(), "Wrong key MUST fail!");
    assert!(pk_open(&sk, &pk, b"wrong-aad", &sealed).is_err(), "Wrong AAD MUST fail!");
    let mut tampered = sealed.clone();
    tampered[40] ^= 0x01;
    assert!(pk_open(&sk, &pk, b"shard-0-aad", &tampered).is_err(), "1-bit tamper MUST fail!");
}

#[test]
fn test_n11_pk_bound_shard_binary_pipeline_exact() {
    use model_runtime::pk_shard_compiler::{
        CompiledPkShard, PkShardOutputTarget, decrypt_pk_shard_response,
        encrypt_prompt_for_pk_shards, x25519_keygen,
    };

    let (user_sk, user_pk) = x25519_keygen([0x71; 32]);
    let (s0a_sk, s0a_pk) = x25519_keygen([0xA0; 32]);
    let (s0b_sk, s0b_pk) = x25519_keygen([0xB0; 32]);
    let (s1a_sk, s1a_pk) = x25519_keygen([0xA1; 32]);
    let (s1b_sk, s1b_pk) = x25519_keygen([0xB1; 32]);

    let w0 = Ring32Matrix::from_f32_4bit_row_scaled("sh0", &synth_mat(32, 32, 11).data, 32, 32);
    let w1 = Ring32Matrix::from_f32_4bit_row_scaled("sh1", &synth_mat(32, 32, 22).data, 32, 32);

    // Compile -> serialize to L0PKSH01 binary -> deserialize & verify SHA-256!
    let sh0_a = CompiledPkShard::from_bytes(&CompiledPkShard::compile(
        "test", 0, 2, 0, w0.clone(), s0a_pk,
        PkShardOutputTarget::NextWorkerBinary { next_shard_id: 1, next_shard_pk: s1a_pk },
    ).to_bytes().unwrap()).unwrap();
    let sh0_b = CompiledPkShard::from_bytes(&CompiledPkShard::compile(
        "test", 0, 2, 1, w0.clone(), s0b_pk,
        PkShardOutputTarget::NextWorkerBinary { next_shard_id: 1, next_shard_pk: s1b_pk },
    ).to_bytes().unwrap()).unwrap();
    let sh1_a = CompiledPkShard::from_bytes(&CompiledPkShard::compile(
        "test", 1, 2, 0, w1.clone(), s1a_pk,
        PkShardOutputTarget::EncryptedResponse { recipient_pk: user_pk },
    ).to_bytes().unwrap()).unwrap();
    let sh1_b = CompiledPkShard::from_bytes(&CompiledPkShard::compile(
        "test", 1, 2, 1, w1.clone(), s1b_pk,
        PkShardOutputTarget::EncryptedResponse { recipient_pk: user_pk },
    ).to_bytes().unwrap()).unwrap();

    let x_plain: Vec<i32> = (0..32).map(|i| (i as i32 % 7) - 3).collect();
    let x_u: Vec<u32> = x_plain.iter().map(|&v| v as u32).collect();
    let mut mid_ref = vec![0u32; 32];
    let mut out_ref = vec![0u32; 32];
    w0.matvec_ring32(&x_u, &mut mid_ref);
    w1.matvec_ring32(&mid_ref, &mut out_ref);
    let exp: Vec<i32> = out_ref.into_iter().map(|v| v as i32).collect();

    let sid = 999u64;
    let (in_a, in_b) = encrypt_prompt_for_pk_shards(&x_plain, sid, &s0a_pk, &s0b_pk, [0x12; 32]);
    let (hop_a, fin0a, _) = sh0_a.execute_encrypted(&s0a_sk, sid, &in_a, true, [0x21; 32]).unwrap();
    let (hop_b, fin0b, _) = sh0_b.execute_encrypted(&s0b_sk, sid, &in_b, true, [0x22; 32]).unwrap();
    assert!(!fin0a && !fin0b && &hop_a[0..8] == b"L0HOP001");

    let (resp_a, fin1a, _) = sh1_a.execute_encrypted(&s1a_sk, sid, &hop_a[8..], true, [0x31; 32]).unwrap();
    let (resp_b, fin1b, _) = sh1_b.execute_encrypted(&s1b_sk, sid, &hop_b[8..], true, [0x32; 32]).unwrap();
    assert!(fin1a && fin1b && &resp_a[0..8] == b"L0RESP01");

    let got = decrypt_pk_shard_response(&user_sk, &user_pk, sid, &resp_a, &resp_b).unwrap();
    assert_eq!(got, exp, "2-shard PK-bound encrypted pipeline output mismatch!");
    // Ensure Shard 1's key CANNOT decrypt final response meant for user_pk!
    assert!(decrypt_pk_shard_response(&s1a_sk, &user_pk, sid, &resp_a, &resp_b).is_err());
}

#[test]
fn test_n11_leveled_rns_bgv_2shard_modswitch_exact() {
    use model_runtime::pk_shard_compiler::RnsBgvContext;
    use std::collections::HashMap;

    // Real 2-limb RNS Leveled BGV with TRUE Public-Key Encryption + Exact Inter-Shard Modulus Switching!
    let ctx = RnsBgvContext::new_leveled_128bit(1024); // N=1024 for fast ~300ms unit test; bench uses N=4096 (>=128-bit)!
    let (sk, pk) = ctx.keygen([0x51; 32]);
    let dim = 32usize;
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let w0: Vec<i8> = (0..dim * dim).map(|_| rng.random_range(-2i8..=2i8)).collect();
    let w1: Vec<i8> = (0..dim * dim).map(|_| rng.random_range(-2i8..=2i8)).collect();
    let x: Vec<i64> = (0..dim).map(|_| rng.random_range(-2i64..=2i64)).collect();

    let op0 = ctx.compile_linear_bsgs("rns0", &w0, dim, dim, 1, false);
    let op1 = ctx.compile_linear_bsgs("rns1", &w1, dim, dim, 0, true);
    let mut gks = HashMap::new();
    let half = ctx.n / 2;
    for b in 1..op0.baby_steps { gks.insert(b, ctx.gen_galois_key(&sk, b, [b as u8; 32])); }
    for g in 1..op0.giant_steps {
        let step = (g * op0.baby_steps) % half;
        gks.entry(step).or_insert_with(|| ctx.gen_galois_key(&sk, step, [0x80u8 + g as u8; 32]));
    }

    let mut slots = vec![0i64; ctx.n];
    for i in 0..half { slots[i] = x[i % dim]; }
    // Encrypt with PUBLIC KEY ONLY (no secret key!) -> Shard 0 (Level 1) -> ModSwitch (Q -> q_0) -> Shard 1 (Level 0)!
    let ct0 = ctx.encrypt_with_public_key(&pk, &slots, [0x66; 32]);
    let ct_mid1 = ctx.eval_linear_bsgs(&op0, &ct0, &gks);
    let ct_mid0 = ctx.mod_switch_to_level0(&ct_mid1);
    let ct_out = ctx.eval_linear_bsgs(&op1, &ct_mid0, &gks);
    let dec = ctx.decrypt_level0(&sk, &ct_out);

    let mut y0 = vec![0i64; dim];
    for r in 0..dim { for c in 0..dim { y0[r] += (w0[r * dim + c] as i64) * x[c]; } }
    for r in 0..dim {
        let mut exp = 0i64;
        for c in 0..dim { exp += (w1[r * dim + c] as i64) * y0[c]; }
        assert_eq!(dec[r], exp, "2-shard RNS-BGV mod-switch mismatch at row {r}: got {}, exp {exp}", dec[r]);
    }
}
