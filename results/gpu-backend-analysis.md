# GPU backend analysis (S3)

## What this machine can test

After `sudo usermod -aG render,video jdt` (2026-11-19), a minimal Vulkan probe sees:

| device | driver | API | CUDA | ROCm | Metal | Vulkan compute (wgpu) |
|---|---|---|---|---|---|---|
| Intel HD Graphics 630 (Kaby Lake GT2, shared DDR4) | Mesa ANV | Vulkan 1.4 | – | – | – | **yes, tested** |
| NVIDIA Quadro M2200 (Maxwell GM206, 4 GB GDDR5) | Mesa NVK on nouveau | Vulkan 1.3 | no (needs the proprietary driver) | – | – | **yes, tested** (boot clocks: nouveau cannot reclock Maxwell 2) |
| llvmpipe (software) | Mesa | Vulkan 1.4 | – | – | – | yes (CI/correctness only) |

- **CUDA, ROCm and Metal are untested on this hardware.** There is no NVIDIA proprietary
  driver, no AMD GPU, and this is not macOS. The wgpu backend compiles for Metal and DX12 as
  well, but those paths have **not been executed**.
- Sessions started before the group change need `sg render -c …` to open the devices.

## The kernel (`crates/latent0-gpu`)

The worker op is `y = W·s mod p`:
- `W` holds public 16-bit integer weights, with one scale per row.
- `s` is a share in F_p, p = 2⁶¹−1.

The result must be **bit-exact**, because the client's Freivalds checks compare field
elements. Floating-point GEMM cannot be used directly, and WGSL has neither 64-bit integers
nor guaranteed f64. The kernel stays exact with f32 FMAs on small integers:

1. The host splits each share into eight 8-bit limbs and sends them as f32 values.
2. The shader splits each i16 weight into an unsigned low byte `wl ∈ [0,255]` and a signed
   high byte `wh ∈ [−128,127]`, so that `w = 256·wh + wl`.
3. One thread owns one row and one segment of ≤ 256 columns. It accumulates `wl·limb` and
   `wh·limb` in f32.
   - Each product is below 2¹⁶ in magnitude.
   - A segment adds at most 256 products: 256·255·255 = 16 646 400 < 2²⁴.
   - So every partial sum is an exactly representable integer, and **no rounding ever
     occurs**.
4. Products of equal power of two are regrouped (`L_g + H_{g−1}`, all < 2²⁵) and written as
   i32 per segment.
5. A second pass sums the segments of each output in emulated 64-bit (u32 pairs with carry).
   This puts no limit on the number of columns.
6. The host folds the nine group sums: `Σ_g V_g·2^(8g) mod p`.
7. Weights are uploaded once per matrix and transposed to `[col-pair][row]` for coalesced
   loads.
   - The device copy lives in a per-`QMatrix` slot (`latent0_kernel::AccelSlot`), so it is
     dropped together with the matrix. An evicted shard can therefore never leave stale
     weights on the GPU.
   - Very large matrices are split into row chunks that each fit one storage binding (the
     Qwen2.5-7B LM head is 152 064 × 3584).
8. All products of a fused round (`W_o`, `W_gu·W_o`, `W_gu`; or `W_d`, `W_qkv'·W_d`, `W_qkv'`)
   go to the device in **one submission** (`latent0_kernel::apply_many`).

A first version used i32 multiplies and a workgroup tree reduction. It was exact but about
10× slower: Intel Gen9 and Maxwell lack fast 32-bit integer multiplies, and the per-row
reduction dominated short rows. Its numbers are in `results/gpu_runs/kernel-{intel,quadro,llvmpipe}.json`.

**Exactness evidence:** `crates/latent0-gpu/tests/exact.rs` compares every output with the
CPU kernel. It covers 1×1 up to 130×4864, 2×32768 and 4×70000 shapes; n = 1…9 tokens; the
weight extremes ±32767 and −32768; shares 0 and p−1; forced row chunking; and batched
submissions. The tests pass on **llvmpipe, Intel HD 630 and Quadro M2200 (NVK)**. They fail
rather than skip when the requested adapter is missing.

## Kernel throughput

Product-weighted throughput (G weight·tokens/s) is `rows·cols·n / time`. Median of 5;
results are checked equal to the CPU result on every shape. The CPU column is the AVX2 f64
kernel with **8 rayon threads** (4 cores, HT). Raw data: `results/gpu_runs/kernel-f32-{intel,quadro}.json`.

| shape (rows×cols) | n | Intel HD 630 | Quadro M2200 (NVK) | CPU 8 thr | Intel vs CPU |
|---|---:|---:|---:|---:|---:|
| 135M qkv 960×576 | 1 | 1.37 ms | 2.24 ms | 0.61 ms | 0.45× |
| 135M qkv 960×576 | 64 | 12.99 ms | 64.26 ms | 22.24 ms | 1.71× |
| 135M gate+up 3072×576 | 16 | 10.23 ms | 50.69 ms | 21.07 ms | 2.06× |
| Qwen0.5B gate+up 9728×896 | 4 | 11.31 ms | 56.03 ms | 36.86 ms | 3.26× |
| Qwen0.5B down 896×4864 | 16 | 19.60 ms | 101.31 ms | 42.38 ms | 2.16× |
| Qwen1.5B gate+up 17920×1536 | 1 | 12.75 ms | 52.89 ms | 27.94 ms | 2.19× |
| Qwen1.5B gate+up 17920×1536 | 64 | 540.08 ms | 2466.77 ms | 1042.77 ms | 1.93× |
| Qwen1.5B down 1536×8960 | 4 | 14.46 ms | 79.38 ms | 32.93 ms | 2.28× |

- **Intel HD 630:** 3.0–3.8 G weight·tokens/s on model-sized matrices, which is 1.5–3.3× the
  8-thread CPU kernel. Small single-token products lose to the CPU because one submission
  plus readback costs about 1 ms.
- **Quadro M2200 under nouveau/NVK:** about 0.7 G weight·tokens/s. That is consistent with
  boot clocks; NVK cannot reclock this GPU. This is a driver limit of this laptop, not a
  property of the kernel. With the NVIDIA driver the card would run at its normal clocks,
  but that path (Vulkan or CUDA) is untested.
- **Peak f32 rate:** the kernel needs 16 FMAs per weight·token. On Intel it reaches about 25%
  of the HD 630's f32 peak. The bottleneck is share-limb loads; caching limbs in workgroup
  memory is the next optimization.

## Integration and policy

- `latent0 worker config --gpu intel` (or `auto`) passes the setting to the worker service and
  then to each party host as `LATENT0_GPU`. The worker advertises the capability `accel:gpu`.
  A device that cannot be opened is logged, and the party uses the CPU kernel.
- `LATENT0_GPU_MIN_WORK` (default 4 M weight·tokens per submission) keeps small products on
  the CPU, where they are faster.
- **Security:** the GPU computes on exactly what the worker CPU already holds, namely public
  weights and one share. Device memory belongs to the worker's trust domain, and no new party
  is introduced. Every party output is still Freivalds-checked by the client against its own
  registry, so a faulty or malicious device produces rejected rounds, never accepted wrong
  output. Nothing in the client, the protocol or the checks changed.
- **Memory:** on an integrated GPU the device copy is extra system RAM, one copy per party
  process. Shared weight pages do not extend to it.

## End to end on the real stack (Qwen2.5-1.5B, fused, 3 workers, LAN)

| workers | 34-token prefill (cold) | 32-token decode | s/token | receipts / rejected | output SHA-256 |
|---|---:|---:|---:|---|---|
| CPU, 1 thread each (`qwen15-lan`) | 17.3 s | 42.68 s | **1.33** | 5733 / 0 | `f18e1bcc…` |
| Intel HD 630, all 3 parties (`qwen15-lan-gpu`) | 56.5 s | 167.54 s | 5.24 | 5733 / 0 | `f18e1bcc…` (identical) |

**On this laptop the GPU loses end to end (3.9× slower).** It is still correct: same output and
0 rejected receipts. The three reasons all come from running three parties on one machine:
- All three parties share **one** integrated GPU, so their submissions queue behind each
  other: about 180 device round trips per generated token.
- Every submission pays a fixed ~1 ms of upload, dispatch and readback.
- The iGPU shares memory bandwidth and the power budget with the CPU cores of the same
  processes.

The kernel benchmark above measures one process with the GPU to itself, which is the
deployment case: one party per machine, each with its own GPU. There the GPU is 1.5–3.3× the
8-thread CPU kernel on these shapes. A single-host stack cannot show that, and the planner
should not schedule several parties onto one integrated GPU. The worker therefore keeps
`--gpu` off by default. Next step: measure one GPU party against one CPU party on separate
machines.
