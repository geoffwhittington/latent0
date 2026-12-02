# Heterogeneous Hardware Target Benchmark Harness (`scripts/bench-targets/`)

Latent0 compiles `L0ART003` artifacts with explicit `HardwareTargetSpec` descriptors (`crates/latent0-universal/src/artifact_v3.rs`).
Only targets actually measured on local hardware are marked `verified_on_host: true`; unmeasured targets are reported honestly as `not_measured_on_this_host`.

## Supported Target Descriptors

| Target ID | Backend | Kernel Format | Measured on Reference Dev Host? |
| :--- | :--- | :--- | :--- |
| `x86_64-linux-avx2` | `cpu_simd` | `q8_row_z64`, `q4_g64_z64`, `fp32_native` | **Yes (`verified_on_host: true`)** |
| `x86_64-linux-avx512` | `cpu_simd` | `q8_row_z64`, `q4_g64_z64`, `fp32_native` | `not_measured_on_this_host` (run script on AVX-512 host) |
| `aarch64-linux-neon` | `cpu_simd` | `q8_row_z64`, `q4_g64_z64`, `fp32_native` | `not_measured_on_this_host` (run script on ARM64 Linux host) |
| `apple-metal` | `metal` | `fp16_tensor`, `q4_g64` | `not_measured_on_this_host` (run script on Apple Silicon host) |
| `nvidia-cuda` | `cuda` | `fp16_tensor`, `bf16_tensor` | `not_measured_on_this_host` (run script on NVIDIA CUDA host) |
| `amd-rocm` | `rocm` | `fp16_tensor`, `bf16_tensor` | `not_measured_on_this_host` (run script on AMD ROCm host) |

## Usage

```bash
bash scripts/bench-targets/run_target_bench.sh results/phase8_runs/hardware_targets_host.json
```
