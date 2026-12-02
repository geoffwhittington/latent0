# Latent0 Physical Hardware Deployment & Benchmark Kits

Turnkey one-command scripts to benchmark native GPU/Metal cryptographic kernels and join physical machines as Latent0 confidential contributor workers:

- **Apple Silicon (M1/M2/M3/M4 Metal):** `bash scripts/physical-deploy/install-and-bench-mac.sh`
- **NVIDIA CUDA (RTX 3060 / 4060 / 4070 / 4090 / A100):** `bash scripts/physical-deploy/install-and-bench-nvidia.sh`
- **AMD ROCm/HIP (RX 7600 / 7900 XTX / MI300):** `bash scripts/physical-deploy/install-and-bench-amd.sh`
- **Join as Contributor Worker:** `bash scripts/physical-deploy/connect-worker.sh https://coord.latent0.com public 6144`

See [`docs/PHYSICAL_TESTING_GUIDE.md`](../../docs/PHYSICAL_TESTING_GUIDE.md) for expected physical measurements, verification commands, and troubleshooting.
