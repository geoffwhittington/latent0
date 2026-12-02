# Correctness & Verification Tests (§13)

The automated Cargo integration test suite lives in `../benchmarks/tests/correctness.rs` and runs via:

```bash
cd experiments/model-compiler
cargo test --release --offline
```

## Coverage

1. `test_baselines_exact_consistency` — AVX2 FP32 vs. scalar FP32, AVX2 `Q4_0 × F32` vs. scalar `Q4_0` across zeros, ±1, ±127, alternating, and random inputs.
2. `test_exp_a_exact_integer_cse_all_basis_and_adversarial` — Mathematically proves exact integer matrix identity (`eval(e_c) == W[:, c]` for every basis vector `c = 0..cols`) plus adversarial inputs for both non-CSE and CSD+CSE compiled IR.
3. `test_exp_b_exact_dict_d2` — Exact output equivalence of `ExactDictD2` against scalar `Q4_0`.
4. `test_exp_c_bitplane_exact_and_overflow_bounds` — Worst-case overflow matrix (`[-8, +7]` weights × `±127` activations) verifying exactness of `bp4_scalar_f32`, `bp4_avx2_i16_exact` (`rel_l2 < 1e-5` vs. `Q4_0 × Q8_0`), and zero `i16` overflow in `bp4_tmac_i8_avx2`.
5. `test_exp_c_exact_finite_field_fp_bit_identical` — 100% bit-identical equality mod `P = 2^61 - 1` between `exec_bitplane_fp_exact` and `latent0_kernel::Q4Matrix::apply`.
6. `test_exp_e_entropy_coded_q4_exact` — 100% bit-exact equivalence of `EntropyQ4Huffman` and `EntropyQ4Zstd` against `Q4_0 × Q8_0`.
7. `test_latent_format_roundtrip_and_tamper_detection` — `.latent` package serialization, deserialization, and 1-bit flip SHA-256 tamper rejection.
