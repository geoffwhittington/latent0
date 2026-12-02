//! Phase 4 §18 — Comprehensive Automated Security, Adversarial & Correctness Test Suite.
//!
//! Covers EVERY required security and correctness test category:
//! 1. Official RFC 7748 X25519 & RFC 9180 Appendix A.2.1 HPKE cryptographic test vectors.
//! 2. Replay attack rejection (`L0HOP002` monotonic sequence validation).
//! 3. Payload & AAD execution-metadata tampering rejection.
//! 4. Invalid `L0PKSH02` Ed25519 artifact signature & payload byte corruption rejection.
//! 5. Unauthorized worker substitution rejection.
//! 6. Cross-session payload injection rejection.
//! 7. Incorrect execution-path stage ordering rejection.
//! 8. Malicious intermediate output detection via Ring-Sound 64-trial Freivalds over `Z_{2^64}`
//!    + explicit proof of the `Z_{2^32}` MSB zero-divisor weakness.
//! 9. Mask & one-time preprocessing reuse / cursor rewind detection.
//! 10. Cross-lane operator / organization / administrative trust-domain violation rejection
//!     (including across multi-epoch failover history!).
//! 11. Unseen prompt + multi-turn conversation + real speculative decoding (KV commit/rollback)
//!     on live 4-worker persistent TCP `SmolLM2-135M-Instruct` vs native FP32!

use ed25519_dalek::SigningKey;
use latent0::model::load_public_model;
use latent0_pkshard::api_gateway::{
    ChatTurn, InputMode, LocalDistributedCluster, SamplingParams, format_chat_prompt,
};
use latent0_pkshard::artifact::{
    CompiledModelManifest, CompiledShard, compile_model_to_shards, load_or_create_publisher_key,
};
use latent0_pkshard::coordinator_planner::ControlPlanePlanner;
use latent0_pkshard::freivalds::{
    PrecomputedRingFreivalds, RING_FREIVALDS_TRIALS_64BIT, naive_ring32_freivalds,
    verify_matvec_field61, verify_matvec_z64_ring_sound,
};
use latent0_pkshard::hpke::{
    HpkeKeypair, from_hex, from_hex_32, setup_base_r, setup_base_s_deterministic, to_hex,
    x25519_dh, x25519_public_from_secret,
};
use latent0_pkshard::mpc2p::PartyPreprocess;
use latent0_pkshard::quant::{Q8RowMatrix, QuantFormat, QuantMatrix};
use latent0_pkshard::wire::{
    FrameHeader, HandoffValidator, MAGIC_HOP_V2, SealedFrame, TensorDType, WIRE_VERSION_V2,
    encode_u64_slice, id_hash16,
};
use latent0_proto::execution_path::{
    FailoverRequest, P2pWorkerDescriptor, PlanPathRequest, ShardArtifactRef, TrustDomain,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn ensure_smollm2_manifest() -> CompiledModelManifest {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.latent0-shards/smollm2-135m-2s");
    let mp = dir.join("manifest.json");
    if mp.exists() {
        if let Ok(b) = std::fs::read(&mp) {
            if let Ok(m) = serde_json::from_slice::<CompiledModelManifest>(&b) {
                if m.shards.iter().all(|s| s.file_path.exists()) {
                    return m;
                }
            }
        }
    }
    let sk = load_or_create_publisher_key(&dir.join("publisher.ed25519.key")).unwrap();
    compile_model_to_shards(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        2,
        QuantFormat::Q8RowZ64,
        &dir,
        &sk,
    )
    .unwrap()
}

#[test]
fn sec_01_rfc7748_and_rfc9180_official_test_vectors() {
    // RFC 7748 Section 6.1
    let a_sk = from_hex_32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a").unwrap();
    let b_sk = from_hex_32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb").unwrap();
    let ss_exp = from_hex_32("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742").unwrap();
    assert_eq!(x25519_dh(&a_sk, &x25519_public_from_secret(&b_sk)).unwrap(), ss_exp);
    // Low-order all-zero point MUST be rejected!
    assert!(x25519_dh(&a_sk, &[0u8; 32]).is_err());

    // RFC 9180 Appendix A.2.1 (DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, ChaCha20Poly1305)
    let ikm_e = from_hex("909a9b35d3dc4713a5e72a4da274b55d3d3821a37e5d099e74a647db583a904b").unwrap();
    let sk_rm = from_hex_32("8057991eef8f1f1af18f4a9491d16a1ce333f695d4db8e38da75975c4478e0fb").unwrap();
    let enc_exp = from_hex_32("1afa08d3dec047a643885163f1180476fa7ddb54c6a8029ea33f95796bf2ac4a").unwrap();
    let ct_exp = from_hex("1c5250d8034ec2b784ba2cfd69dbdb8af406cfe3ff938e131f0def8c8b60b4db21993c62ce81883d2dd1b51a28").unwrap();
    let info = from_hex("4f6465206f6e2061204772656369616e2055726e").unwrap();
    let aad = from_hex("436f756e742d30").unwrap();
    let pt = b"Beauty is truth, truth beauty";

    let kp_r = HpkeKeypair::from_secret(sk_rm);
    let (enc, mut s_ctx) = setup_base_s_deterministic(&kp_r.pk, &info, &ikm_e).unwrap();
    assert_eq!(enc, enc_exp);
    let ct = s_ctx.seal(&aad, pt).unwrap();
    assert_eq!(ct, ct_exp);
    let mut r_ctx = setup_base_r(&enc, &kp_r.sk, &info).unwrap();
    assert_eq!(r_ctx.open(&aad, &ct).unwrap(), pt);
}

#[test]
fn sec_02_replay_tamper_wrong_stage_unauth_worker_cross_session_and_window_bounds() {
    let mut rng = ChaCha20Rng::seed_from_u64(505);
    let dst = HpkeKeypair::generate(&mut rng);
    let sess = [0x11u8; 16];
    let path = [0x22u8; 16];

    let base_hdr = FrameHeader {
        magic: *MAGIC_HOP_V2,
        version: WIRE_VERSION_V2,
        flags: 0,
        session_id: sess,
        path_id: path,
        route_epoch: 3,
        token_pos: 10,
        batch_pos: 1,
        stage_index: 1,
        party_id: 0,
        tensor_dtype: TensorDType::Z64AdditiveShare,
        source_id_hash: id_hash16("w-a0"),
        dest_id_hash: id_hash16("w-a1"),
        artifact_id_hash: id_hash16("sha256:art-stage1"),
        tensor_dim0: 1,
        tensor_dim1: 8,
        sequence_no: 1,
    };
    let payload = encode_u64_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let wire = SealedFrame::seal(&mut rng, base_hdr.clone(), &dst.pk, &payload)
        .unwrap()
        .to_bytes();

    let mut v = HandoffValidator {
        expected_session_id: sess,
        expected_path_id: path,
        active_route_epoch: 3,
        expected_stage_index: 1,
        expected_party_id: 0,
        expected_source_hash: id_hash16("w-a0"),
        expected_dest_hash: id_hash16("w-a1"),
        expected_artifact_hash: id_hash16("sha256:art-stage1"),
        window_start_pos: 0,
        window_end_pos: 64,
        last_accepted_seq: 0,
    };

    // Valid frame passes once
    let f = SealedFrame::from_bytes(&wire).unwrap();
    v.validate_and_advance(&f.header).unwrap();
    assert_eq!(f.open(&dst.sk).unwrap(), payload);

    // Replay attack rejected
    assert!(v.validate_and_advance(&f.header).is_err());

    // Payload bit-flip tamper rejected by AEAD
    let mut bad_ct = wire.clone();
    let last = bad_ct.len() - 1;
    bad_ct[last] ^= 0x40;
    assert!(SealedFrame::from_bytes(&bad_ct).unwrap().open(&dst.sk).is_err());

    // Header metadata tamper (flipping route_epoch / token_pos / sequence_no) rejected by AAD!
    for byte_idx in [44usize, 52, 60, 120] {
        let mut bad_hdr = wire.clone();
        bad_hdr[byte_idx] ^= 0x01;
        assert!(SealedFrame::from_bytes(&bad_hdr).unwrap().open(&dst.sk).is_err());
    }

    // Cross-session injection
    let mut cs = base_hdr.clone(); cs.session_id = [0x99u8; 16]; cs.sequence_no = 2;
    assert!(v.validate_and_advance(&cs).is_err());

    // Unauthorized worker substitution
    let mut uw = base_hdr.clone(); uw.source_id_hash = id_hash16("w-rogue"); uw.sequence_no = 2;
    assert!(v.validate_and_advance(&uw).is_err());

    // Incorrect execution-path ordering (wrong stage)
    let mut ws = base_hdr.clone(); ws.stage_index = 0; ws.sequence_no = 2;
    assert!(v.validate_and_advance(&ws).is_err());

    // Outside authorized rolling token window
    let mut ow = base_hdr.clone(); ow.token_pos = 64; ow.sequence_no = 2;
    assert!(v.validate_and_advance(&ow).is_err());

    // Stale route epoch
    let mut se = base_hdr.clone(); se.route_epoch = 2; se.sequence_no = 2;
    assert!(v.validate_and_advance(&se).is_err());
}

#[test]
fn sec_03_invalid_artifact_signature_and_payload_tamper_rejected() {
    let manifest = ensure_smollm2_manifest();
    let shard0 = &manifest.shards[0].file_path;
    // Valid load succeeds
    let ok = CompiledShard::load_verified(shard0, None).unwrap();
    assert_eq!(ok.header.artifact_id, manifest.shards[0].artifact_id);

    // Untrusted publisher public key rejected
    assert!(CompiledShard::load_verified(shard0, Some(&[0xAAu8; 32])).is_err());

    // Corrupted signature byte rejected
    let tmp = std::env::temp_dir().join(format!("sec03-bad-{}.l0pksh02", uuid::Uuid::new_v4().simple()));
    let mut raw = std::fs::read(shard0).unwrap();
    let hdr_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    raw[16 + hdr_len] ^= 0xFF; // flip first byte of Ed25519 signature!
    std::fs::write(&tmp, &raw).unwrap();
    assert!(CompiledShard::load_verified(&tmp, None).is_err());

    // Corrupted weight payload byte rejected by SHA-256 check!
    let mut raw2 = std::fs::read(shard0).unwrap();
    let end = raw2.len() - 1;
    raw2[end] ^= 0x01;
    std::fs::write(&tmp, &raw2).unwrap();
    assert!(CompiledShard::load_verified(&tmp, None).is_err());
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn sec_04_ring_sound_freivalds_catches_malicious_msb_and_lsb_outputs_and_proves_z32_flaw() {
    // 1. Prove naive 2-check Z_{2^32} misses +2^31 zero-divisor attack ~25% of the time!
    let (rows, cols) = (16, 16);
    let w32: Vec<i32> = (0..rows * cols).map(|i| ((i * 5) % 13) as i32 - 6).collect();
    let x32: Vec<u32> = (0..cols).map(|j| j as u32 * 13 + 7).collect();
    let mut y32 = vec![0u32; rows];
    for i in 0..rows {
        for j in 0..cols {
            y32[i] = y32[i].wrapping_add((w32[i * cols + j] as u32).wrapping_mul(x32[j]));
        }
    }
    let mut forged32 = y32.clone();
    forged32[0] = forged32[0].wrapping_add(1u32 << 31);
    let missed = (0..400u64)
        .filter(|&s| naive_ring32_freivalds(&w32, rows, cols, &x32, &forged32, 2, s))
        .count();
    assert!(missed >= 60 && missed <= 145, "expected ~25% (100/400) MSB forgery escapes on naive Z_2^32, got {missed}/400");

    // 2. Ring-sound 64-trial binary Freivalds over Z_{2^64} catches 100% of MSB (+2^63), mid-bit, and LSB (+1) forgeries!
    let wf: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.21).cos()).collect();
    let qm = QuantMatrix::Q8Row(Q8RowMatrix::quantize(&wf, rows, cols));
    let x64: Vec<u64> = (0..cols).map(|j| (j as u64 + 1) * 65536).collect();
    let y64 = qm.matvec_z64(&x64);
    let pre = PrecomputedRingFreivalds::precompute(&qm, [0x77u8; 32], RING_FREIVALDS_TRIALS_64BIT);
    assert!(pre.verify(&x64, &y64));
    assert!(verify_matvec_z64_ring_sound(&qm, &x64, &y64, [0x77u8; 32], RING_FREIVALDS_TRIALS_64BIT));

    for delta in [1u64 << 63, 1u64 << 62, 1u64 << 32, 1u64] {
        let mut forged = y64.clone();
        forged[3] = forged[3].wrapping_add(delta);
        assert!(!pre.verify(&x64, &forged));
    }

    // 3. Prime-field F_{2^61-1} Freivalds (1 check <= 2^{-61} because prime field has NO zero divisors!)
    let p = latent0_field::P;
    let w_f: Vec<Vec<u64>> = (0..8).map(|i| (0..8).map(|j| ((i * 8 + j + 1) as u64) % p).collect()).collect();
    let x_f: Vec<u64> = (0..8).map(|j| (j as u64 + 5) % p).collect();
    let y_f: Vec<u64> = (0..8).map(|i| (0..8).fold(0u64, |acc, j| latent0_field::add(acc, latent0_field::mul(w_f[i][j], x_f[j])))).collect();
    assert!(verify_matvec_field61(&w_f, &x_f, &y_f, [0x12u8; 32]));
    let mut bad_yf = y_f.clone();
    bad_yf[0] = latent0_field::add(bad_yf[0], 1);
    assert!(!verify_matvec_field61(&w_f, &x_f, &bad_yf, [0x12u8; 32]));
}

#[test]
fn sec_05_preprocessing_reuse_and_cross_lane_operator_violations_rejected() {
    // 1. Preprocessing reuse / cursor rewind detection
    let (mut p0, _) = PartyPreprocess::finite_pair([0x88u8; 32], 10, 4, 0, 0, 0);
    p0.assert_monotonic_cursor(0).unwrap();
    p0.assert_monotonic_cursor(5).unwrap();
    assert!(p0.assert_monotonic_cursor(4).is_err(), "cursor rewind MUST be rejected!");
    p0.wipe_unused();
    assert!(p0.assert_monotonic_cursor(3).is_err());

    // 2. Cross-lane operator, org, AND admin_domain conflict enforcement (even across distinct worker IDs!)
    let planner = ControlPlanePlanner::new(SigningKey::from_bytes(&[0x55u8; 32]));
    let mk = |id: &str, op: &str, org: &str, adm: &str| P2pWorkerDescriptor {
        worker_id: id.into(),
        trust_domain: TrustDomain::new(op, org, adm),
        ed25519_pk_hex: to_hex(&[1u8; 32]),
        x25519_pk_hex: to_hex(&[2u8; 32]),
        p2p_endpoint: "127.0.0.1:21000".into(),
        target_abi: "x86_64-linux-avx2".into(),
        max_memory_bytes: 8 << 30,
        free_memory_bytes: 6 << 30,
        max_sessions: 4,
        active_sessions: 0,
        pool_ids: vec!["personal".into()],
        public_opted_in: true,
        artifacts: vec![ShardArtifactRef {
            artifact_id: "sha256:s0".into(),
            model_id: "m".into(),
            shard_index: 0,
            total_shards: 1,
            layer_start: 0,
            layer_end: 1,
            target_abi: "x86_64-linux-avx2".into(),
            quant_format: "q8_row_z64".into(),
            size_bytes: 1024,
            resident_in_ram: true,
        }],
        gpu_capabilities: Vec::new(),
        rtt_ms_estimate: 1.0,
        healthy: true,
        last_heartbeat_unix_ms: 0,
    };
    // Different worker IDs, different operator labels, SAME org_id -> MUST BE REJECTED!
    planner.register_worker(mk("w1", "op:a", "org:shared-corp", "adm:1"));
    planner.register_worker(mk("w2", "op:b", "org:shared-corp", "adm:2"));
    let req = PlanPathRequest {
        session_id: uuid::Uuid::new_v4().to_string(),
        model_id: "m".into(),
        pool_id: "personal".into(),
        context_budget: 256,
        generation_budget: 32,
        window_tokens: 32,
        privacy_mode: "pk_sealed_mpc2p_v1".into(),
        api_recipient_x25519_pk_hex: to_hex(&[3u8; 32]),
        api_recipient_endpoint: "inline-reply".into(),
        speculative_batch_limit: 4,
        max_credits: None,
        preferred_shards: Some(1),
        accelerator_preference: None,
    };
    assert!(planner.plan_path(&req).is_err(), "same org_id across lanes MUST be rejected!");

    // Now add truly independent worker w3 -> succeeds!
    planner.register_worker(mk("w3", "op:c", "org:independent-c", "adm:3"));
    let planned = planner.plan_path(&req).unwrap();
    // Failover Lane 0 -> MUST NOT pick w2 (same org as w1) or w3 (opposite lane!), so fails safely!
    let l0_w = planned.path.lanes[0].stages[0].worker_id.clone();
    let fo_err = planner.handle_failover(&FailoverRequest {
        path_id: planned.path.path_id,
        session_id: planned.path.session_id,
        failed_party_id: 0,
        failed_stage_index: 0,
        failed_worker_id: l0_w,
        reason: "test".into(),
    });
    // Wait: w2 has org:shared-corp which matches w1 (Lane 0's own org, NOT Lane 1's org:independent-c!),
    // so w2 CAN validly replace w1 on Lane 0 without touching Lane 1! Let's verify Lane 1 STILL cannot use w2!
    let fo = fo_err.unwrap();
    assert_eq!(fo.replacement_worker_id, "w2");
    // Now failing Lane 1 MUST fail because ONLY w1/w2 (historical Lane 0 org!) exist!
    let l1_w = fo.path.lanes[1].stages[0].worker_id.clone();
    assert!(planner.handle_failover(&FailoverRequest {
        path_id: fo.path.path_id,
        session_id: fo.path.session_id,
        failed_party_id: 1,
        failed_stage_index: 0,
        failed_worker_id: l1_w,
        reason: "test2".into(),
    }).is_err());
}

#[test]
fn sec_06_unseen_multiturn_and_speculative_decoding_exact_match() {
    let manifest = ensure_smollm2_manifest();
    let mut cluster = LocalDistributedCluster::boot_from_manifest(manifest.clone(), false, false).unwrap();

    // Multi-turn unseen prompt (tests real multi-turn chat template + longer context!)
    let turns = vec![
        ChatTurn { role: "user".into(), content: "Remember the number 42.".into() },
        ChatTurn { role: "assistant".into(), content: "Got it, I will remember the number 42.".into() },
        ChatTurn { role: "user".into(), content: "What number did I ask you to remember? Reply with just the number.".into() },
    ];
    let prompt_str = format_chat_prompt(&manifest.model_id, &turns);
    let plain = load_public_model(&manifest.model_id).unwrap();
    let prompt_ids: Vec<u32> = plain.tokenizer.encode(prompt_str.as_str(), false).unwrap().get_ids().to_vec();
    let plain_logits_t = plain.baseline_logits(&prompt_ids).unwrap();
    let plain_all = plain_logits_t.to_vec2::<f32>().unwrap();
    let plain_last = plain_all.last().unwrap();
    let mut plain_ranked: Vec<(u32, f32)> = plain_last.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
    plain_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let plain_top5: Vec<u32> = plain_ranked.iter().take(5).map(|x| x.0).collect();

    let params = SamplingParams { max_tokens: 16, temperature: 0.0, ..Default::default() };

    // 1. Ordinary autoregressive decode
    let std_rep = cluster
        .generate_chat(
            &turns,
            &params,
            InputMode::WorkerDpfEmbedding,
            64,
            0,
            Arc::new(AtomicBool::new(false)),
            |_, _| {},
        )
        .unwrap();
    eprintln!(
        "Multi-turn protected response: {:?} | prot_top1={} vs fp32_top5={:?}",
        std_rep.generated_text, std_rep.first_token_top5[0].0, plain_top5
    );
    assert!(
        plain_top5.contains(&std_rep.first_token_top5[0].0),
        "protected multi-turn top-1 {} not in FP32 top-5 {:?}",
        std_rep.first_token_top5[0].0,
        plain_top5
    );
    assert!(!std_rep.generated_text.trim().is_empty());
    assert_eq!(std_rep.coordinator_payload_bytes, 0);

    // 2. Speculative decoding on the exact same prompt -> MUST match ordinary decode token-for-token!
    let spec_rep = cluster
        .generate_speculative(
            &prompt_ids,
            &params,
            3,
            InputMode::WorkerDpfEmbedding,
            0,
            Arc::new(AtomicBool::new(false)),
            |_, _| {},
        )
        .unwrap();
    eprintln!(
        "Speculative response: {:?} (proposed={}, accepted={})",
        spec_rep.generated_text, spec_rep.speculative_proposed, spec_rep.speculative_accepted
    );
    assert_eq!(
        spec_rep.generated_token_ids, std_rep.generated_token_ids,
        "speculative decoding MUST preserve exact greedy token sequence!"
    );
    assert_eq!(spec_rep.coordinator_payload_bytes, 0);
}
