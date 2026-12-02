//! Comprehensive correctness, exactness, adversarial boundary, overflow, and `.latent`
//! package integrity tests (§13).

use model_compiler::exp_a_arith::{compile_arith_program, validate_exact_integer};
use model_compiler::exp_b_dict::ExactDictD2;
use model_compiler::exp_c_bitplane::{BitplaneFpMatrix, BitplaneMatrix};
use model_compiler::exp_e_superopt::{EntropyQ4Huffman, EntropyQ4Zstd};
use model_compiler::format::{
    HardwareReqs, LatentPackage, LatentPackageWriter, ModelArchMeta,
};
use model_compiler::weights::{MatrixF32, MatrixQ4, compute_error};
use model_runtime::baselines::{
    Q4Interleaved, matvec_f32_avx2, matvec_f32_scalar, matvec_latent0_q4, matvec_q4_f32_avx2,
    matvec_q4_q8_avx2, matvec_q4_scalar, quantize_act_to_fp,
};
use model_runtime::exec_a::exec_arith_ir_interp;
use model_runtime::exec_b::exec_exact_dict_d2;
use model_runtime::exec_c::{
    exec_bitplane_avx2_i8_fast, exec_bitplane_avx2_i16_exact, exec_bitplane_fp_exact,
    exec_bitplane_scalar_f32,
};
use model_runtime::exec_e::{exec_entropy_q4_huffman, exec_entropy_q4_zstd};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn make_synth_matrix(rows: usize, cols: usize, seed: u64) -> MatrixF32 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let data = (0..rows * cols)
        .map(|_| rng.random_range(-0.5f32..0.5f32))
        .collect();
    MatrixF32 {
        name: format!("synth_{rows}x{cols}"),
        model_id: "test".into(),
        rows,
        cols,
        data,
        sha256: String::new(),
    }
}

fn adversarial_inputs(cols: usize) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(999);
    vec![
        vec![0.0; cols],                                                  // all zeros
        vec![1.0; cols],                                                  // all +1
        vec![-1.0; cols],                                                 // all -1
        vec![127.0; cols],                                                // large positive boundary
        vec![-127.0; cols],                                               // large negative boundary
        (0..cols).map(|i| if i % 2 == 0 { 10.0 } else { -10.0 }).collect(), // alternating
        (0..cols).map(|_| rng.random_range(-5.0..5.0)).collect(),         // random
    ]
}

#[test]
fn test_baselines_exact_consistency() {
    let m = make_synth_matrix(96, 128, 1);
    let q4 = MatrixQ4::quantize_f32(&m);
    let q4i = Q4Interleaved::from_q4(&q4);

    for x in adversarial_inputs(m.cols) {
        let mut y_fp_s = vec![0.0; m.rows];
        let mut y_fp_v = vec![0.0; m.rows];
        matvec_f32_scalar(&m, &x, &mut y_fp_s);
        matvec_f32_avx2(&m, &x, &mut y_fp_v, false);
        assert!(compute_error(&y_fp_s, &y_fp_v).max_abs_err < 1e-3);

        let mut y_q4_s = vec![0.0; m.rows];
        let mut y_q4_v = vec![0.0; m.rows];
        matvec_q4_scalar(&q4, &x, &mut y_q4_s);
        matvec_q4_f32_avx2(&q4i, &x, &mut y_q4_v, false);
        assert!(compute_error(&y_q4_s, &y_q4_v).max_abs_err < 1e-3);
    }
}

#[test]
fn test_exp_a_exact_integer_cse_all_basis_and_adversarial() {
    let m = make_synth_matrix(64, 64, 2);
    let q4 = MatrixQ4::quantize_f32(&m);
    let q4i = Q4Interleaved::from_q4(&q4);

    let prog_nocse = compile_arith_program(&q4, 64, 64, false, 0);
    let prog_cse = compile_arith_program(&q4, 64, 64, true, 64);
    validate_exact_integer(&prog_nocse, &q4).expect("no-CSE exact identity failed");
    validate_exact_integer(&prog_cse, &q4).expect("CSE exact identity failed");

    for x in adversarial_inputs(64) {
        let mut y_ref = vec![0.0; 64];
        let mut y_ir = vec![0.0; 64];
        matvec_q4_q8_avx2(&q4i, &x, &mut y_ref, false);
        exec_arith_ir_interp(&prog_cse, &x, &mut y_ir);
        let e = compute_error(&y_ref, &y_ir);
        assert!(e.max_abs_err < 1e-3, "Exp A IR mismatch: {e:?}");
    }
}

#[test]
fn test_exp_b_exact_dict_d2() {
    let m = make_synth_matrix(64, 96, 3);
    let q4 = MatrixQ4::quantize_f32(&m);
    let d2 = ExactDictD2::compile(&q4);

    for x in adversarial_inputs(96) {
        let mut y_ref = vec![0.0; 64];
        let mut y_d2 = vec![0.0; 64];
        matvec_q4_scalar(&q4, &x, &mut y_ref);
        exec_exact_dict_d2(&d2, &x, &mut y_d2);
        let e = compute_error(&y_ref, &y_d2);
        assert!(e.max_abs_err < 1e-3, "Exp B ExactDictD2 mismatch: {e:?}");
    }
}

#[test]
fn test_exp_c_bitplane_exact_and_overflow_bounds() {
    // Worst-case overflow matrix: alternating -8 and +7 weights everywhere!
    let rows = 64;
    let cols = 128;
    let mut data = vec![0.0f32; rows * cols];
    for i in 0..data.len() {
        data[i] = if i % 2 == 0 { -8.0 } else { 7.0 };
    }
    let m = MatrixF32 {
        name: "overflow_test".into(),
        model_id: "test".into(),
        rows,
        cols,
        data,
        sha256: String::new(),
    };
    let q4 = MatrixQ4::quantize_f32(&m);
    let q4i = Q4Interleaved::from_q4(&q4);
    let bp4 = BitplaneMatrix::compile_exact_q4(&q4);

    for x in adversarial_inputs(cols) {
        let mut y_q4_s = vec![0.0; rows];
        let mut y_bp_s = vec![0.0; rows];
        matvec_q4_scalar(&q4, &x, &mut y_q4_s);
        exec_bitplane_scalar_f32(&bp4, &x, &mut y_bp_s);
        assert!(
            compute_error(&y_q4_s, &y_bp_s).max_abs_err < 1e-2,
            "bp4_scalar_f32 mismatch on adversarial input"
        );

        let mut y_q4q8 = vec![0.0; rows];
        let mut y_bp16 = vec![0.0; rows];
        matvec_q4_q8_avx2(&q4i, &x, &mut y_q4q8, false);
        exec_bitplane_avx2_i16_exact(&bp4, &x, &mut y_bp16, false);
        let e16 = compute_error(&y_q4q8, &y_bp16);
        assert!(
            e16.rel_l2 < 1e-5,
            "bp4_avx2_i16_exact MUST match Q4_0xQ8_0! got {e16:?}"
        );

        // Verify T-MAC fast i8 does NOT overflow even on worst-case [-8,+7] x [±127]!
        let mut y_bp8 = vec![0.0; rows];
        exec_bitplane_avx2_i8_fast(&bp4, &x, &mut y_bp8, false);
        let e8 = compute_error(&y_q4_s, &y_bp8);
        assert!(
            e8.rel_l2 < 0.03,
            "bp4_tmac_i8_avx2 overflowed or drifted on worst-case input: {e8:?}"
        );
    }
}

#[test]
fn test_exp_c_exact_finite_field_fp_bit_identical() {
    let m = make_synth_matrix(64, 128, 7);
    let (l0_q4, _) = MatrixQ4::to_latent0_q4(&m).unwrap();
    let bp_fp = BitplaneFpMatrix::from_latent0_q4(&l0_q4);

    for x in adversarial_inputs(128) {
        let x_fp = quantize_act_to_fp(&x, 20);
        let expected = matvec_latent0_q4(&l0_q4, &x_fp);
        let got = exec_bitplane_fp_exact(&bp_fp, &x_fp, true);
        assert_eq!(expected, got, "F_P bitplane output must be 100% bit-identical mod P");
    }
}

#[test]
fn test_exp_e_entropy_coded_q4_exact() {
    let m = make_synth_matrix(96, 128, 11);
    let q4 = MatrixQ4::quantize_f32(&m);
    let q4i = Q4Interleaved::from_q4(&q4);
    let huff = EntropyQ4Huffman::compile(&q4, 32);
    let ez = EntropyQ4Zstd::compile(&q4, 32, 3);

    for x in adversarial_inputs(128) {
        let mut y_ref = vec![0.0; 96];
        let mut y_huff = vec![0.0; 96];
        let mut y_zstd = vec![0.0; 96];
        matvec_q4_q8_avx2(&q4i, &x, &mut y_ref, false);
        exec_entropy_q4_huffman(&huff, &x, &mut y_huff);
        exec_entropy_q4_zstd(&ez, &x, &mut y_zstd);

        assert!(compute_error(&y_ref, &y_huff).rel_l2 < 1e-6, "Huffman Q4 must be exact");
        assert!(compute_error(&y_ref, &y_zstd).rel_l2 < 1e-6, "Zstd Q4 must be exact");
    }
}

#[test]
fn test_latent_format_roundtrip_and_tamper_detection() {
    let m = make_synth_matrix(64, 64, 19);
    let q4 = MatrixQ4::quantize_f32(&m);
    let bp = BitplaneMatrix::compile_exact_q4(&q4);

    let arch = ModelArchMeta {
        model_id: "unit-test".into(),
        source_sha256: "00".repeat(32),
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        vocab_size: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        tie_word_embeddings: true,
        bos_token_id: 1,
        eos_token_id: 2,
    };
    let hw = HardwareReqs {
        arch: "x86_64".into(),
        required_features: vec!["avx2".into()],
        compile_profile: "test".into(),
    };

    let mut w = LatentPackageWriter::new(arch, hw, b"{}".to_vec());
    w.add_q4("m_q4", &q4);
    w.add_bitplane("m_bp", &bp, true);

    let tmp = std::env::temp_dir().join("latent0_unit_test_pkg.latent");
    let (_man, sha, _len) = w.write_to_file(&tmp).unwrap();

    let pkg = LatentPackage::load_file(&tmp).unwrap();
    assert_eq!(pkg.file_sha256, sha);
    assert_eq!(pkg.manifest.tensors.len(), 2);

    // Flip 1 bit in the package and verify SHA-256 tamper detection fails!
    let mut corrupted = std::fs::read(&tmp).unwrap();
    corrupted[40] ^= 0x01;
    assert!(
        LatentPackage::from_bytes(&corrupted).is_err(),
        "Tampered .latent package MUST fail SHA-256 verification"
    );
    let _ = std::fs::remove_file(&tmp);
}

// =========================================================================
// Phase 2 Correctness, Orthogonality, Kernel Exactness & Packaging Tests
// =========================================================================

#[test]
fn test_p2_tied_quarot_orthogonality_and_fast_inverse() {
    use model_compiler::basis::{FastResidualRotation, build_orthogonal_hadamard, check_orthogonal};
    for &dim in &[64usize, 192, 576] {
        let seed = 0x90A7_1234 + dim as u64;
        let r = build_orthogonal_hadamard(dim, seed);
        let orth_err = check_orthogonal(&r, dim).expect("R must be orthogonal");
        assert!(orth_err < 1e-6);

        let fast = FastResidualRotation::new(dim, seed);
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.31).sin()) * 2.5).collect();

        // Compare fast O(d (log p2 + m)) apply_r against dense R * x!
        let mut y_dense = vec![0.0f32; dim];
        for i in 0..dim {
            let mut s = 0.0f64;
            for j in 0..dim {
                s += r[i * dim + j] * x[j] as f64;
            }
            y_dense[i] = s as f32;
        }
        let mut y_fast = x.clone();
        fast.apply_r(&mut y_fast);
        let e_fwd = compute_error(&y_dense, &y_fast);
        assert!(e_fwd.max_abs_err < 1e-4, "FastResidualRotation apply_r mismatch for dim={dim}: {e_fwd:?}");

        // Verify R^T (R x) == x identically!
        fast.apply_rt(&mut y_fast);
        let e_inv = compute_error(&x, &y_fast);
        assert!(e_inv.max_abs_err < 1e-4, "FastResidualRotation apply_rt inverse mismatch for dim={dim}: {e_inv:?}");
    }
}

#[test]
fn test_p2_balanced_odd_and_twos_comp_bitplanes_avx2_exact() {
    use model_compiler::gptq::{BitplaneGrid, quantize_gptq_bitplane};
    use model_runtime::fast_kernels::{FastOp, PreparedAct};

    let m = make_synth_matrix(64, 128, 42);
    for &(bits, grid) in &[
        (4usize, BitplaneGrid::TwosComplement),
        (3, BitplaneGrid::BalancedOdd),
        (2, BitplaneGrid::BalancedOdd),
    ] {
        let (cb, _) = quantize_gptq_bitplane(&m, bits, grid, None, None, 0.02);
        let op = FastOp::CalibBp(cb.clone());
        let u_max = ((1i32 << bits) - 1) as f32;

        // Reference scalar dequantized matrix using the exact same Q8_0 quantized activations!
        for x in adversarial_inputs(128) {
            let mut act = PreparedAct::new(128);
            act.prepare_q8(&x);
            act.ensure_i16_lut();
            let mut y_avx2 = vec![0.0f32; 64];
            op.matvec_prepared(&x, &act, &mut y_avx2, 1);

            // Reconstruct exact dequantized x_q8 and weights to compare exact integer math!
            let mut x_q8 = vec![0.0f32; 128];
            for b in 0..4 {
                let d = act.q8_scales[b];
                for k in 0..32 {
                    x_q8[b * 32 + k] = act.q8_qs[b * 32 + k] as f32 * d;
                }
            }
            let mut y_ref = vec![0.0f32; 64];
            let bp = &cb.bp;
            for rt in 0..bp.n_row_tiles {
                for blk in 0..bp.n_blocks {
                    let sc_base = (rt * bp.n_blocks + blk) * 32;
                    let blk_base = (rt * bp.n_blocks + blk) * bits * 4 * 32;
                    for rr in 0..32 {
                        let r = rt * 32 + rr;
                        let d = bp.tiled_scales[sc_base + rr].to_f32();
                        let mut codes = [0u8; 32];
                        for p in 0..bits {
                            for gp in 0..4 {
                                let byte = bp.tiled_planes[blk_base + (p * 4 + gp) * 32 + rr];
                                for i in 0..4 {
                                    if (byte >> i) & 1 != 0 { codes[8 * gp + i] |= 1 << p; }
                                    if ((byte >> 4) >> i) & 1 != 0 { codes[8 * gp + 4 + i] |= 1 << p; }
                                }
                            }
                        }
                        for k in 0..32 {
                            let wv = if grid == BitplaneGrid::BalancedOdd {
                                (2.0 * codes[k] as f32 - u_max) * d
                            } else {
                                let sb = 1u8 << (bits - 1);
                                let q = if codes[k] & sb != 0 { codes[k] as i32 - (1 << bits) } else { codes[k] as i32 };
                                q as f32 * d
                            };
                            y_ref[r] += wv * x_q8[blk * 32 + k];
                        }
                    }
                }
            }
            if let Some(ref sp) = cb.sparse {
                for r in 0..64 {
                    for idx in sp.row_ptr[r] as usize..sp.row_ptr[r + 1] as usize {
                        y_ref[r] += sp.vals_f32[idx] * x[sp.col_idx[idx] as usize];
                    }
                }
            }
            let err = compute_error(&y_ref, &y_avx2);
            assert!(
                err.rel_l2 < 1e-4,
                "CalibBp bits={bits} grid={grid:?} AVX2 mismatch vs scalar: {err:?}"
            );
        }
    }
}

#[test]
fn test_p2_calib_vq2x4_and_vgptq_finite_and_accurate() {
    use model_compiler::gptq::{CalibVq2x4Block, HessianAccum};
    use model_runtime::fast_kernels::exec_calib_vq2x4_avx2;

    let m = make_synth_matrix(64, 128, 77);
    let mut h = HessianAccum::new(128);
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let xs: Vec<Vec<f32>> = (0..160)
        .map(|_| (0..128).map(|_| rng.random_range(-1.0..1.0)).collect())
        .collect();
    h.add_batch(&xs);
    let u = h.cholesky_hinv(0.05);
    let hd = h.diag_h();

    let vq = CalibVq2x4Block::compile(&m, Some(&hd), 6);
    let vgptq = CalibVq2x4Block::compile_vgptq(&m, &u, Some(&hd), 6);

    let x = &xs[0];
    let mut y_ref = vec![0.0f32; 64];
    let mut y_vq = vec![0.0f32; 64];
    let mut y_vg = vec![0.0f32; 64];
    matvec_f32_avx2(&m, x, &mut y_ref, false);
    exec_calib_vq2x4_avx2(&vq, x, &mut y_vq, 1);
    exec_calib_vq2x4_avx2(&vgptq, x, &mut y_vg, 1);

    assert!(y_vq.iter().all(|v| v.is_finite()), "VQ produced non-finite values");
    assert!(y_vg.iter().all(|v| v.is_finite()), "V-GPTQ produced non-finite values");
    assert!(compute_error(&y_ref, &y_vq).rel_l2 < 0.45);
    assert!(compute_error(&y_ref, &y_vg).rel_l2 < 0.45);
}

#[test]
fn test_p2_svdllm_beats_naive_svd_under_anisotropic_activations() {
    use model_compiler::exp_d_factor::LowRankQ4;
    use model_compiler::gptq::HessianAccum;
    use model_compiler::svdllm::compile_svdllm_q4;
    use model_runtime::exec_d::LowRankRuntime;

    let m = make_synth_matrix(64, 128, 88);
    let mut rng = ChaCha8Rng::seed_from_u64(555);
    // Strongly anisotropic activations: first 16 channels have 10x larger variance!
    let xs: Vec<Vec<f32>> = (0..200)
        .map(|_| {
            (0..128)
                .map(|j| {
                    let s = if j < 16 { 10.0 } else { 0.5 };
                    rng.random_range(-1.0..1.0) * s
                })
                .collect()
        })
        .collect();
    let mut h = HessianAccum::new(128);
    h.add_batch(&xs);

    let naive = LowRankRuntime::from_compiled(&LowRankQ4::compile(&m, 24));
    let svdllm = LowRankRuntime::from_compiled(&compile_svdllm_q4(&m, &h, 24, 0.05));

    let mut err_naive = 0.0f64;
    let mut err_svdllm = 0.0f64;
    for x in xs.iter().take(20) {
        let mut y_ref = vec![0.0f32; 64];
        let mut y_n = vec![0.0f32; 64];
        let mut y_s = vec![0.0f32; 64];
        matvec_f32_avx2(&m, x, &mut y_ref, false);
        naive.exec(x, &mut y_n, false);
        svdllm.exec(x, &mut y_s, false);
        err_naive += compute_error(&y_ref, &y_n).rel_l2;
        err_svdllm += compute_error(&y_ref, &y_s).rel_l2;
    }
    assert!(
        err_svdllm < err_naive * 0.7,
        "SVD-LLM ({err_svdllm:.4}) must substantially beat naive SVD ({err_naive:.4}) under anisotropic activations!"
    );
}

#[test]
fn test_p2_latent_v2_calib_bp_roundtrip_and_cache() {
    use model_compiler::cache::{CompileCache, CompileCacheEntry};
    use model_compiler::gptq::{BitplaneGrid, quantize_gptq_bitplane};
    use model_compiler::quant_ext::MatrixQ8;

    let m = make_synth_matrix(64, 64, 99);
    let (cb3, _) = quantize_gptq_bitplane(&m, 3, BitplaneGrid::BalancedOdd, None, None, 0.01);
    let q8 = MatrixQ8::quantize_f32(&m);

    let arch = ModelArchMeta {
        model_id: "unit-test-v2".into(),
        source_sha256: "11".repeat(32),
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        vocab_size: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        tie_word_embeddings: true,
        bos_token_id: 1,
        eos_token_id: 2,
    };
    let hw = HardwareReqs {
        arch: "x86_64".into(),
        required_features: vec!["avx2".into(), "f16c".into()],
        compile_profile: "p2_test".into(),
    };
    let mut w = LatentPackageWriter::new(arch, hw, b"{}".to_vec());
    w.residual_rot_seed = Some(0x90A7_0701);
    w.add_calib_bitplane("m_cb3", &cb3);
    w.add_q8("m_q8", &q8);

    let tmp = std::env::temp_dir().join("latent0_p2_v2_test.latent");
    let (man, sha, bytes) = w.write_to_file(&tmp).unwrap();
    assert_eq!(man.format_version, 2);
    assert_eq!(man.residual_rot_seed, Some(0x90A7_0701));

    let pkg = LatentPackage::load_file(&tmp).unwrap();
    assert_eq!(pkg.file_sha256, sha);
    assert_eq!(pkg.manifest.tensors.len(), 2);
    let _ = std::fs::remove_file(&tmp);

    // CompileCache round-trip
    let ctmp = std::env::temp_dir().join("latent0_p2_cache_test.json");
    let mut cache = CompileCache::default();
    let key = CompileCache::make_key("abc", "avx2", "calib12", "p2_test");
    cache.insert(CompileCacheEntry {
        cache_key: key.clone(),
        model_id: "unit-test-v2".into(),
        model_sha256: "abc".into(),
        hw_isa: "avx2".into(),
        calib_hash: "calib12".into(),
        profile: "p2_test".into(),
        output_path: "out.latent".into(),
        package_sha256: sha,
        package_bytes: bytes,
        compile_time_s: 0.1,
        backend_counts: man.backend_counts,
    });
    cache.save(&ctmp).unwrap();
    let loaded = CompileCache::load(&ctmp);
    assert!(loaded.lookup(&key).is_some());
    let _ = std::fs::remove_file(&ctmp);
}

// =========================================================================
// Phase 3 Kernel Exactness, Batched GEMM, Progressive Bitplane & Stream v3 Tests
// =========================================================================

#[test]
fn test_p3_q4_repack_unsigned_maddubs_exact_and_batched() {
    use model_compiler::quant_ext::quantize_q4_mse;
    use model_runtime::fast_kernels::PreparedAct;
    use model_runtime::spin_pool::{FastSpinPool, Q4Repack4x32};

    let m = make_synth_matrix(128, 256, 301);
    let q4 = quantize_q4_mse(&m);
    let q4i = Q4Interleaved::from_q4(&q4);
    let q4r = Q4Repack4x32::from_q4(&q4);
    let pool = FastSpinPool::new(4);

    let inputs = adversarial_inputs(256);
    for x in &inputs {
        let mut y_ref = vec![0.0f32; 128];
        let mut y_repack = vec![0.0f32; 128];
        matvec_q4_q8_avx2(&q4i, x, &mut y_ref, false);
        let mut act = PreparedAct::new(256);
        act.prepare_q8(x);
        q4r.matvec_pool(&act, &mut y_repack, &pool);
        let e = compute_error(&y_ref, &y_repack);
        assert!(
            e.rel_l2 < 1e-5,
            "Q4Repack4x32 unsigned-maddubs mismatch vs Q4Interleaved: {e:?}"
        );
    }

    // Batched M=4 GEMM must match individual single-token matvecs!
    let batch_x = &inputs[3..7];
    let mut acts: Vec<PreparedAct> = batch_x
        .iter()
        .map(|x| {
            let mut a = PreparedAct::new(256);
            a.prepare_q8(x);
            a
        })
        .collect();
    let mut ys_batch: Vec<Vec<f32>> = vec![vec![0.0; 128]; 4];
    {
        let mut y_mut: Vec<&mut [f32]> = ys_batch.iter_mut().map(|v| v.as_mut_slice()).collect();
        q4r.exec_batch_range(&acts, &mut y_mut, 0, q4r.n_row4);
    }
    for (t, x) in batch_x.iter().enumerate() {
        let mut y_ref = vec![0.0f32; 128];
        matvec_q4_q8_avx2(&q4i, x, &mut y_ref, false);
        let e = compute_error(&y_ref, &ys_batch[t]);
        assert!(e.rel_l2 < 1e-5, "Q4Repack4x32 batch[{t}] mismatch: {e:?}");
        let _ = &mut acts[t];
    }
}

#[test]
fn test_p3_group_bitplane_exact_progressive_and_batched() {
    use model_compiler::bp_group::GroupBitplaneMatrix;
    use model_compiler::gptq::BitplaneGrid;
    use model_runtime::bp_group_exec::{GroupPreparedAct, SpinOp, exec_group_bp_pool};
    use model_runtime::spin_pool::FastSpinPool;

    let m = make_synth_matrix(96, 256, 302);
    let pool = FastSpinPool::new(4);
    let inputs = adversarial_inputs(256);

    for &(bits, gs, grid) in &[
        (4usize, 64usize, BitplaneGrid::TwosComplement),
        (3, 64, BitplaneGrid::BalancedOdd),
        (3, 128, BitplaneGrid::BalancedOdd),
        (2, 64, BitplaneGrid::BalancedOdd),
    ] {
        let gbp = GroupBitplaneMatrix::compile(&m, bits, gs, grid, None, None, 0.0);
        let sub_per_g = gs / 32;

        for x in &inputs {
            let mut act = GroupPreparedAct::new(256, gs);
            act.prepare(x, gs);
            act.ensure_i16_lut();

            // Reconstruct exact dequantized x_q8
            let mut x_q8 = vec![0.0f32; 256];
            for g in 0..gbp.n_groups {
                let d = act.g_scales[g];
                for k in 0..gs {
                    x_q8[g * gs + k] = act.q8_qs[g * gs + k] as f32 * d;
                }
            }

            // Test full precision AND progressive MSB-first truncation (for bits >= 3)!
            let test_active: Vec<usize> = if bits >= 3 { vec![bits, bits - 1] } else { vec![bits] };
            for &ab in &test_active {
                let mut y_avx2 = vec![0.0f32; 96];
                exec_group_bp_pool(&gbp, x, &act, &mut y_avx2, ab, &pool);

                // Scalar reference matching MSB-first active_bits truncation
                let mut y_ref = vec![0.0f32; 96];
                let shift_unused = bits - ab;
                let u_max_active = ((1i32 << ab) - 1) as f32;
                let scale_mult = (1i32 << shift_unused) as f32;
                for rt in 0..gbp.n_row_tiles {
                    for g in 0..gbp.n_groups {
                        let sc_base = (rt * gbp.n_groups + g) * 32;
                        for rr in 0..32 {
                            let r = rt * 32 + rr;
                            if r >= gbp.rows { continue; }
                            let d = gbp.tiled_scales[sc_base + rr].to_f32();
                            for s in 0..sub_per_g {
                                let sb = g * sub_per_g + s;
                                let mut codes = [0u8; 32];
                                for p in 0..ab {
                                    let bit_pos = ab - 1 - p;
                                    for gp in 0..4 {
                                        let byte = gbp.planes[p][((rt * gbp.n_sub32 + sb) * 4 + gp) * 32 + rr];
                                        for i in 0..4 {
                                            if (byte >> i) & 1 != 0 { codes[8 * gp + i] |= 1 << bit_pos; }
                                            if ((byte >> 4) >> i) & 1 != 0 { codes[8 * gp + 4 + i] |= 1 << bit_pos; }
                                        }
                                    }
                                }
                                for k in 0..32 {
                                    let wv = match grid {
                                        BitplaneGrid::BalancedOdd => {
                                            (2.0 * codes[k] as f32 - u_max_active) * scale_mult * d
                                        }
                                        BitplaneGrid::TwosComplement => {
                                            let sb_mask = 1u8 << (ab - 1);
                                            let q = if codes[k] & sb_mask != 0 {
                                                codes[k] as i32 - (1 << ab)
                                            } else {
                                                codes[k] as i32
                                            };
                                            (q as f32) * scale_mult * d
                                        }
                                    };
                                    y_ref[r] += wv * x_q8[sb * 32 + k];
                                }
                            }
                        }
                    }
                }
                let e = compute_error(&y_ref, &y_avx2);
                assert!(
                    e.rel_l2 < 1e-4,
                    "GroupBp bits={bits} ab={ab} gs={gs} grid={grid:?} mismatch: {e:?}"
                );
            }
        }

        // Batched M=4 check
        let batch_x = &inputs[3..7];
        let xrefs: Vec<&[f32]> = batch_x.iter().map(|v| v.as_slice()).collect();
        let gbp_acts: Vec<GroupPreparedAct> = batch_x
            .iter()
            .map(|x| {
                let mut a = GroupPreparedAct::new(256, gs);
                a.prepare(x, gs);
                a.ensure_i16_lut();
                a
            })
            .collect();
        let q8_dummy: Vec<model_runtime::fast_kernels::PreparedAct> = Vec::new();
        let op = SpinOp::GroupBp(gbp.clone());
        let mut ys_batch = vec![vec![0.0f32; 96]; 4];
        {
            let mut y_mut: Vec<&mut [f32]> = ys_batch.iter_mut().map(|v| v.as_mut_slice()).collect();
            op.matmul_batch_pool(&xrefs, &q8_dummy, &gbp_acts, &mut y_mut, bits, &pool);
        }
        for t in 0..4 {
            let mut y_single = vec![0.0f32; 96];
            exec_group_bp_pool(&gbp, &batch_x[t], &gbp_acts[t], &mut y_single, bits, &pool);
            let e = compute_error(&y_single, &ys_batch[t]);
            assert!(e.rel_l2 < 1e-5, "GroupBp batch[{t}] mismatch: {e:?}");
        }

        // Interleaved single-stream layout MUST be 100% identical to separate-plane layout (single + batch)!
        let gbp_ip = gbp.clone().into_interleaved();
        assert_eq!(gbp_ip.total_bytes(), gbp.total_bytes());
        let mut y_sep = vec![0.0f32; 96];
        let mut y_ip = vec![0.0f32; 96];
        exec_group_bp_pool(&gbp, &batch_x[0], &gbp_acts[0], &mut y_sep, bits, &pool);
        exec_group_bp_pool(&gbp_ip, &batch_x[0], &gbp_acts[0], &mut y_ip, bits, &pool);
        assert!(
            compute_error(&y_sep, &y_ip).rel_l2 < 1e-6,
            "Interleaved GroupBp single-token mismatch vs separate-plane!"
        );
        let op_ip = SpinOp::GroupBp(gbp_ip);
        let mut ys_ip = vec![vec![0.0f32; 96]; 4];
        {
            let mut y_mut: Vec<&mut [f32]> = ys_ip.iter_mut().map(|v| v.as_mut_slice()).collect();
            op_ip.matmul_batch_pool(&xrefs, &q8_dummy, &gbp_acts, &mut y_mut, bits, &pool);
        }
        for t in 0..4 {
            assert!(
                compute_error(&ys_batch[t], &ys_ip[t]).rel_l2 < 1e-6,
                "Interleaved GroupBp batch[{t}] mismatch vs separate-plane!"
            );
        }
    }
}

#[test]
fn test_p3_vq2x4_i16_finite_and_accurate() {
    use model_compiler::bp_group::Vq2x4I16;
    use model_runtime::bp_group_exec::exec_vq2x4_i16_pool;
    use model_runtime::spin_pool::FastSpinPool;

    let m = make_synth_matrix(64, 128, 303);
    let vq = Vq2x4I16::compile(&m, 64, None, 8);
    let pool = FastSpinPool::new(4);

    for x in adversarial_inputs(128) {
        let mut y_ref = vec![0.0f32; 64];
        let mut y_vq = vec![0.0f32; 64];
        matvec_f32_avx2(&m, &x, &mut y_ref, false);
        exec_vq2x4_i16_pool(&vq, &x, &mut y_vq, &pool);
        assert!(y_vq.iter().all(|v| v.is_finite()), "Vq2x4I16 non-finite!");
        if y_ref.iter().any(|&v| v.abs() > 1e-6) {
            let e = compute_error(&y_ref, &y_vq);
            assert!(e.rel_l2 < 0.42, "Vq2x4I16 rel_l2 too high: {e:?}");
        }
    }
}

#[test]
fn test_p3_latent_v3_stream_modes_identical() {
    use model_compiler::latent_v3::{V3WeightMode, compile_hf_to_latent_v3};
    use model_runtime::stream_exec::{StreamMode, run_streaming_v3};

    let tmp = std::env::temp_dir().join("latent0_p3_stream_v3_test.latent");
    let _ = std::fs::remove_file(&tmp);
    let (man, _bytes) = compile_hf_to_latent_v3(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        &tmp,
        V3WeightMode::Q4Repack4x32,
        0,
        Some(2), // fast 2-layer real-weight round-trip!
    )
    .expect("compile_hf_to_latent_v3 failed");
    assert_eq!(man.layer_chunks.len(), 2);

    let prompt = "The capital of France is";
    let res_res = run_streaming_v3(&tmp, StreamMode::Resident, prompt, 8, 4, false).unwrap();
    let res_mm = run_streaming_v3(&tmp, StreamMode::MmapEvict, prompt, 8, 4, false).unwrap();
    let res_pr = run_streaming_v3(&tmp, StreamMode::PreadRing, prompt, 8, 4, false).unwrap();

    assert_eq!(
        res_res.generated_text, res_mm.generated_text,
        "MmapEvict must produce 100% identical output to Resident"
    );
    assert_eq!(
        res_res.generated_text, res_pr.generated_text,
        "PreadRing must produce 100% identical output to Resident"
    );

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_p3_structural_direct_factor_execution_and_audit() {
    use model_compiler::gptq::HessianAccum;
    use model_compiler::structural::{
        FactorQuant, StructuralCompileConfig, StructuralKind, compile_structural_group,
        matched_random_group_control,
    };
    use model_runtime::spin_pool::FastSpinPool;
    use model_runtime::structural_exec::StructuralGroupRuntime;

    // Construct 4 matrices sharing a true rank-16 subspace so structural compression MUST beat random control!
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let rows = 64;
    let cols = 128;
    let r_true = 16;
    let u_true: Vec<f32> = (0..rows * r_true).map(|_| rng.random_range(-0.5..0.5)).collect();
    let v_true: Vec<f32> = (0..r_true * cols).map(|_| rng.random_range(-0.5..0.5)).collect();
    let mut mats = Vec::new();
    for g in 0..4 {
        let c_g: Vec<f32> = (0..r_true * r_true).map(|_| rng.random_range(-0.8..0.8)).collect();
        let mut data = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let mut s = 0.0f32;
                for a in 0..r_true {
                    for b in 0..r_true {
                        s += u_true[i * r_true + a] * c_g[a * r_true + b] * v_true[b * cols + j];
                    }
                }
                data[i * cols + j] = s + rng.random_range(-0.01..0.01);
            }
        }
        mats.push(MatrixF32 {
            name: format!("shared_{g}"),
            model_id: "test".into(),
            rows,
            cols,
            data,
            sha256: String::new(),
        });
    }

    let xs: Vec<Vec<f32>> = (0..256)
        .map(|_| (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect())
        .collect();
    let mut h = HessianAccum::new(cols);
    h.add_batch(&xs);
    let pool = FastSpinPool::new(2);

    for kind in [
        StructuralKind::BasisSharing,
        StructuralKind::MoeSvd,
        StructuralKind::D2MoeDelta,
        StructuralKind::TuckerUvc,
        StructuralKind::BasePlusTucker,
    ] {
        // 1. Verify exact algebraic correctness with FP16 factors (`rel_l2 < 0.08`, `cos > 0.996`)!
        let cfg_fp16 = StructuralCompileConfig {
            kind,
            rank_u: 16,
            rank_v: 16,
            shared_quant: FactorQuant::Fp16,
            core_quant: FactorQuant::Fp16,
            sparse_resid_frac: 0.0,
            teacher_realign: true,
            use_whitening: true,
            damp: 0.05,
        };
        let rt_fp = StructuralGroupRuntime::from_compiled(&compile_structural_group(0, &[0, 1, 2, 3], &mats, Some(&xs), Some(&h), cfg_fp16, 42));
        let x_test: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.29).cos()) * 1.1).collect();
        let mut y_ref = vec![0.0f32; rows];
        let mut y_fp = vec![0.0f32; rows];
        matvec_f32_avx2(&mats[0], &x_test, &mut y_ref, false);
        rt_fp.exec_member(0, &x_test, &mut y_fp, &pool);
        let err_fp = compute_error(&y_ref, &y_fp);
        assert!(
            err_fp.rel_l2 < 0.08 && err_fp.cosine_sim > 0.996,
            "Structural {kind:?} FP16 algebraic accuracy failed: {err_fp:?}"
        );

        // 2. Verify quantized BP4 shared + BP3 core direct AVX2 execution!
        let cfg = StructuralCompileConfig {
            kind,
            rank_u: 16,
            rank_v: 16,
            shared_quant: FactorQuant::Bp4G64,
            core_quant: FactorQuant::Bp3G32,
            sparse_resid_frac: 0.0,
            teacher_realign: true,
            use_whitening: true,
            damp: 0.05,
        };
        let compiled = compile_structural_group(0, &[0, 1, 2, 3], &mats, Some(&xs), Some(&h), cfg, 42);
        assert!(compiled.audit.effective_bpw > 0.0 && compiled.audit.total_stored_bytes > 0);
        let rt = StructuralGroupRuntime::from_compiled(&compiled);

        let mut y_got = vec![0.0f32; rows];
        rt.exec_member(0, &x_test, &mut y_got, &pool);
        assert!(y_got.iter().all(|v| v.is_finite()));
        let err = compute_error(&y_ref, &y_got);
        assert!(
            err.rel_l2 < 0.42 && err.cosine_sim > 0.91,
            "Structural {kind:?} BP4/BP3 direct execution error too high: {err:?}"
        );
    }

    // Verify TuckerUvc on genuine shared subspace beats matched random control cleanly!
    let rand_mats = matched_random_group_control(&mats, 999);
    let t_cfg = StructuralCompileConfig {
        kind: StructuralKind::TuckerUvc,
        rank_u: 16,
        rank_v: 16,
        shared_quant: FactorQuant::Fp16,
        core_quant: FactorQuant::Fp16,
        sparse_resid_frac: 0.0,
        teacher_realign: true,
        use_whitening: false,
        damp: 0.05,
    };
    let g_real = StructuralGroupRuntime::from_compiled(&compile_structural_group(0, &[0, 1, 2, 3], &mats, Some(&xs), None, t_cfg, 42));
    let g_rand = StructuralGroupRuntime::from_compiled(&compile_structural_group(0, &[0, 1, 2, 3], &rand_mats, Some(&xs), None, t_cfg, 42));
    let mut y_ref = vec![0.0f32; rows];
    let mut y_real = vec![0.0f32; rows];
    let mut y_rand_ref = vec![0.0f32; rows];
    let mut y_rand_got = vec![0.0f32; rows];
    matvec_f32_avx2(&mats[0], &xs[0], &mut y_ref, false);
    g_real.exec_member(0, &xs[0], &mut y_real, &pool);
    matvec_f32_avx2(&rand_mats[0], &xs[0], &mut y_rand_ref, false);
    g_rand.exec_member(0, &xs[0], &mut y_rand_got, &pool);
    let e_real = compute_error(&y_ref, &y_real).rel_l2;
    let e_rand = compute_error(&y_rand_ref, &y_rand_got).rel_l2;
    assert!(
        e_real < e_rand * 0.25,
        "Genuine shared subspace ({e_real:.4}) MUST dramatically beat matched random control ({e_rand:.4})"
    );
}
