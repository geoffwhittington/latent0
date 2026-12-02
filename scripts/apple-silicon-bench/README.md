# Latent0 Portable Apple Silicon (`M1/M2/M3/M4`) & ARM64 NEON Benchmark Package

> **Honesty Disclosure:** This package was created on an `x86_64` Intel Core i7-7820HQ Linux host. No Apple Silicon or GPU measurements were fabricated or reported without physical testing. Run this standalone crate directly on any macOS Apple Silicon (`aarch64-apple-darwin`) or ARM64 Linux machine to benchmark Latent0's protected arithmetic kernels and verify bit-exact cross-architecture wire compatibility with `x86_64` workers.

## Quick Start on Apple Silicon (`M1 / M2 / M3 / M4`)

```bash
cd scripts/apple-silicon-bench
RUSTFLAGS="-C target-cpu=native" cargo run --release
```

## What It Benchmarks
1. **Cross-Architecture Canonical Wire Contract Check:** Verifies identical little-endian `Z_{2^{64}}` / `Z_{2^{128}}` share encoding & `Z_{2^{128}} → Z_{2^{64}}` local shift output bit-for-bit against `x86_64` AVX2 reference vectors.
2. **ARM64 NEON / Unified Memory `Z_{2^{128}}` Q4 Ring Matvec (`576×576` & `3584×3584`).**
3. **Zero-Dealer `RSS3P` Ring Multiplication (`18,944`-wide `Qwen2.5-7B` SwiGLU width).**
4. **RNS Negacyclic NTT (`N = 4096` & `N = 8192`) for 0-Round Leveled CKKS.**
5. **Emits `apple_silicon_bench_result.json`** ready for `scripts/upload-run.py`.
