# Adaptive Private Shard Execution & Client-Aided GPU Inference

> **Status:** Architecture specification & security boundary contract for Latent0's multi-backend private execution layer (`shamir`, `ring32`, `ring32-gpu`, `tee`, and validated per-shard `hybrid` execution).
> **Honesty rule:** Latent0's legacy keyed-transform research prototype (`crates/latent0-research`) is **not** cryptographically secure. Production privacy rests exclusively on the verifiable cryptographic protocols (`shamir`, `ring32`, `ring32-gpu`) and, where explicitly requested and genuinely attested on silicon, hardware confidential computing (`tee`). Unattested development VMs or local emulators are **never** treated as hardware-attested TEEs.

---

## 1. Core Architectural Principle

**TEE is a per-worker, per-shard capability — never a network-wide execution mode.**

Heterogeneous contributor fleets combine:
- Consumer NVIDIA GPUs (Vulkan / CUDA-class, no TEE)
- Consumer AMD GPUs (Vulkan / ROCm-class, no TEE)
- Apple Silicon Macs (Metal unified memory, no remotely attested server TEE)
- Commodity x86_64 / ARM64 CPUs (AVX2/AVX-512/NEON, no TEE)
- Hardware-attested CPU TEE nodes (AMD SEV-SNP, Intel TDX)
- Future confidential-computing GPUs (NVIDIA CC-On H100/B200 with verified SPDM/RIM attestation)

### Claimed vs. Verified Capabilities

Workers self-report hardware traits on registration (`capabilities` array):
- **CPU / ISA:** `arch:x86_64|aarch64`, `isa:avx2`, `isa:avx512`, `isa:neon`, `threads:<N>`
- **Memory & Cache:** `mem:<bytes>`, `disk:<bytes>`, `warm` layer ranges (only recorded after verified load)
- **GPU:** `gpu:nvidia|amd|apple|intel|vulkan`, `gpu_backend:metal|vulkan|dx12|cuda|rocm`, `gpu_type:discrete|integrated`, `gpu_vram_mb:<MB>`, `ring:u32-gpu` (advertised only when an exact GPU accelerator is actively installed on the worker)
- **Protocols:** `secret-sharing` (Shamir `F_{2^{61}-1}`), `ring:u32` (2-party additive `Z_{2^{32}}`), `tee-shard:v1` (per-shard confidential execution)
- **Claimed TEE (UNTRUSTED until attested):** `tee:amd-sev-snp`, `tee:intel-tdx`, `tee:nvidia-cc`, or `tee:dev-unattested-local` (dev opt-in only)

**Trust rule:**
1. The coordinator and API treat `tee:*` capability strings purely as **scheduling hints (claimed capabilities)** — never as proof of a genuine enclave.
2. **Only cryptographic attestation verification** (fresh 16-byte client nonce bound to the worker's pinned Noise_NK static public key + pinned hardware root CA chain `ARK -> ASK -> VCEK -> Report` + `DEBUG=0` + optional measurement allowlist) upgrades a session to `tee_attested: true`.
3. Every verified response surfaces both `privacy_policy`, `security_mode`, per-shard execution metadata, and `tee_attested: bool` so clients and auditors can distinguish hardware-attested execution from cryptographic or dev-mode execution.

---

## 2. Supported Execution Methods

| Method | Identifier | Parties / Shard | Trust Assumption | Verification | WAN RTTs / Token (32L, unfused) |
|---|---|---|---|---|---|
| Shamir Secret Sharing | `shamir` | 3 (t=1, n=3) | Any 1 party may be compromised (t=1 privacy) | Exact `F_{2^{61}-1}` Freivalds (`<= 2^{-61}`) | `129` (1-near hides far parties via seed prefetch) |
| Ring32 Additive Sharing | `ring32` | 2 (n=2) | 1-of-2 non-colluding operators | Exact lifted `F_{2^{61}-1}` Freivalds (`<= 2^{-61}`) | `129` (27–34% less wire bytes; 2.3–3.8× faster compute) |
| Client-Aided Masked GPU | `ring32-gpu` | 2 (1 GPU + 1 seed helper) | 1-of-2 non-colluding operators; **GPU is untrusted** | Exact lifted `F_{2^{61}-1}` Freivalds (`<= 2^{-61}`) | `129` (exact `u32` WGSL GPU matmul, zero float drift) |
| Attested CPU TEE (Full) | `tee` | 1 attested CPU TEE | Hardware silicon (AMD SEV-SNP) + verified code | Pinned ARK→ASK→VCEK→Report + Ed25519 receipt | **1 RTT total** (streaming inside Noise_NK) |
| Attested CPU TEE (Shard) | `tee-shard` (in `hybrid`) | 1 attested CPU TEE for shard `[a..b)` | Hardware silicon for shard `[a..b)` + crypto for other shards | Pinned ARK→ASK→VCEK→Report + Ed25519 receipt | **1 RTT per TEE shard** (eliminates `4·(b-a)` RTTs!) |
| Attested GPU TEE | `tee-gpu` *(future)* | 1 attested CC GPU | Hardware CPU+GPU TEE (SPDM/RIM) | **NOT YET IMPLEMENTED / UNVERIFIED** | N/A (rejected fail-closed) |

---

## 3. Client-Aided Private GPU Inference (`ring32-gpu`)

### Protocol Construction

For any public linear weight matrix $W \in \mathbb{Z}^{m \times k}$ (registered and hash-verified via coordinator-signed manifests) and private quantized activation vector $x \in [-B_x, B_x]^k \subset \mathbb{Z}_{2^{32}}^k$:

1. **Fresh per-round mask sampling:** The client samples a fresh 32-byte CSPRNG seed $\text{seed}_r \leftarrow \{0,1\}^{256}$ for every `(layer, op, token_batch)` round (never reused across tokens, layers, or requests) and expands $r = \text{ChaCha20}(\text{seed}_r) \in \mathbb{Z}_{2^{32}}^k$.
2. **Offline / off-critical-path correction (`W · r`):** The client sends the 32-byte $\text{seed}_r$ to **Party 0** (a non-colluding helper worker, CPU or GPU, scheduled strictly in a distinct operator trust domain from Party 1). Because $\text{seed}_r$ does not depend on $x$, the client pipelines $\text{seed}_r$ rounds ahead (`seed prefetching`) so Party 0 computes $y_0 = W \cdot (-r) \bmod 2^{32}$ completely off the critical path.
3. **Online masked GPU computation (`W · (x + r)`):** Once the client holds the current activation $x$, it computes the one-time-pad masked vector
   $$x_{\text{masked}} = x + r \pmod{2^{32}}$$
   and sends $x_{\text{masked}}$ over a pinned Noise_NK channel to **Party 1 (the untrusted consumer GPU worker)**. Party 1 executes an **exact integer `u32` WGSL compute shader** (`crates/latent0-gpu`, portable across NVIDIA Vulkan, AMD Vulkan/ROCm, and Apple Metal) computing
   $$z = W \cdot x_{\text{masked}} \pmod{2^{32}}$$
   with **zero floating-point approximation** and returns $z$ plus an Ed25519 signed receipt.
4. **Client reconstruction & exact `F_P` Freivalds verification:**
   - The client reconstructs $y_{\text{u32}} = (z + y_0) \bmod 2^{32}$, interprets it as signed `i32`, and checks exact equality against the lifted prime-field Freivalds proof over $\mathbb{F}_{2^{61}-1}$:
     $$v^T \cdot x \stackrel{?}{\equiv} r_{\text{fv}}^T \cdot \text{lift}_{\mathbb{F}_P}(y_{\text{i32}}) \pmod{2^{61}-1}$$
     where $v = W^T r_{\text{fv}} \bmod (2^{61}-1)$ is computed via 2-party additive distributed Freivalds preprocessing (zero client shard downloads).

### Explicit Security & Correctness Guarantees

| Security Question | Concrete Answer in Latent0 |
|---|---|
| **How are masks sampled?** | Fresh 256-bit CSPRNG seed per `(round, token_batch)` expanded via ChaCha20 into uniform $\mathbb{Z}_{2^{32}}^k$. |
| **How is `W · r` obtained without revealing `x`?** | Computed by a **non-colluding Party 0** (distinct operator trust domain enforced by both scheduler and client exposure ledger) from the 32-byte seed alone — Party 0 never sees $x$ or $x_{\text{masked}}$. |
| **Can workers correlate masks across requests or repeated tokens?** | **No.** Every single matrix call uses an independent fresh 256-bit seed. Even identical prompts or repeated tokens produce fresh independent uniform masks $x_{\text{masked}} \sim \text{Uniform}(\mathbb{Z}_{2^{32}}^k)$. |
| **Are model weights public or confidential?** | **Public, integrity-verified** (open-weight HF models registered with coordinator-signed SHA-256 manifests). Only user prompts, activations, KV states, and outputs are private. |
| **How are fixed-point quantization & `2^{32}` overflow handled?** | Dynamic per-token activation scaling bounds $\|W \cdot x\|_\infty < 2^{30}$ (keeping $> 2\times$ headroom below `i32::MAX`). Because `ring32` computes mod $2^{32}$ while Freivalds checks the signed `i32` output over $\mathbb{F}_{2^{61}-1}$ ($2^{61}-1 \gg 2^{32}$), **any** unexpected $2^{32}$ wraparound causes $y_{\text{i32}} \neq Wx$ in $\mathbb{F}_P$ and is caught with probability $\ge 1 - 2^{-61}$, automatically triggering an exact $\mathbb{F}_P$ fallback round. |
| **How are malicious GPU results detected?** | Exact lifted $\mathbb{F}_{2^{61}-1}$ Freivalds verification on every single round catches **arbitrary** GPU tampering, silent bit flips, or wrong weights with soundness error $\le 2^{-61}$ (not the weaker $1/2$ zero-divisor bound of naive $\mathbb{Z}_{2^{32}}$ Freivalds!). |
| **Collusion boundary:** | Information-theoretically private against any single compromised party (untrusted GPU OR untrusted seed helper), and against the blind coordinator. **Not** private if Party 0 and Party 1 collude (explicitly documented as 1-of-2 non-collusion, identical to `ring32`, compared to `shamir`'s 1-of-3). |

---

## 4. CPU TEE vs. GPU Boundary (Honest Hardware Scope)

- **AMD SEV-SNP** encrypts guest VM RAM and CPU register state against the host OS/hypervisor.
- **Ordinary PCIe GPUs are OUTSIDE the CPU TEE trust boundary.** DMA transfers over PCIe and VRAM on a non-CC GPU are readable by a malicious host.
- Therefore, Latent0's `tee` and `tee-shard` backends execute **strictly on confidential CPU (`tee_gpu_offload: false`)**.
- Hardware attestation requires `/dev/sev-guest` (`SNP_GET_EXT_REPORT` / `SNP_GET_REPORT`) + pinned AMD ARK (`Milan` / `Genoa` / `Turin`) -> `ASK` -> `VCEK` -> `Report` verification + `DEBUG=0`. On hosts without real SEV-SNP silicon (such as local developer laptops), `tee` attestation is **unverified** and rejected fail-closed by `TeePolicy::strict()`.

---

## 5. Client Privacy Policies & Validated Cross-Shard Transitions

Clients specify an explicit `privacy_policy` (optional; defaults safely based on `security_mode`) and `security_mode`:

| `privacy_policy` | Allowed Shard Backends | Forbidden Shard Backends |
|---|---|---|
| `crypto_only` *(default when `security_mode` is unset/`shamir`/`ring32`/`ring32-gpu`)* | `shamir`, `ring32`, `ring32-gpu` | `tee`, `tee-shard`, `dev-unattested-local` |
| `tee_attested` *(default when `security_mode="tee"`)* | Hardware-attested `tee` / `tee-shard` only | `shamir`, `ring32`, `ring32-gpu`, unattested `dev-unattested-local` |
| `any_approved` *(default when `security_mode="hybrid"`)* | `shamir`, `ring32`, `ring32-gpu`, hardware-attested `tee` / `tee-shard` | Unattested `dev-unattested-local` (unless explicit dev flag), plaintext |

**Invariant:** Automatic scheduling **NEVER** silently weakens the requested `privacy_policy`. If no valid worker placement satisfies the policy, placement is rejected cleanly rather than falling back to a weaker mode.

### Cross-Shard Transition Matrix

| Transition (`Shard A -> Shard B`) | Allowed Under Policy | Boundary Mechanism | Security Proof |
|---|---|---|---|
| `Shamir -> Shamir` | `crypto_only`, `any_approved` | Client already runs nonlinearities (`RMSNorm/Attn/SiLU`) between layers; re-shares fresh Shamir shares for Shard B | Zero plaintext leaves client |
| `Ring32 / Ring32-GPU -> Shamir` (or vice versa) | `crypto_only`, `any_approved` | Client reconstructs & Freivalds-verifies Shard A output, runs layer nonlinearity, generates fresh shares/masks for Shard B | Zero plaintext leaves client; coordinator sees only Noise_NK ciphertext |
| `Attested TEE Shard [0..k) -> Ring32 / Shamir Shard [k..L]` | **`any_approved` / `hybrid` ONLY** | Client receives hidden state from TEE Shard A over pinned Noise_NK (with Ed25519 receipt), immediately secret-shares / masks it before sending to Shard B | Coordinator never sees plaintext; Shard B workers only see uniform shares; TEE boundary limited to layers `[0..k)` |
| `Ring32 / Shamir Shard [0..k) -> Attested TEE Shard [k..L]` | **`any_approved` / `hybrid` ONLY** | Client verifies Shard A output via Freivalds, sends hidden state over pinned Noise_NK to attested TEE Shard B (which executes layers `[k..L]` in **1 RTT**) | Ordinary Shard A workers never see plaintext; TEE Shard B is hardware-attested |
| `Attested TEE Shard A -> Attested TEE Shard B` | `tee_attested`, `any_approved` | Client-relayed pinned Noise_NK (each shard verified with fresh nonce against pinned AMD ARK) | All activations remain inside client or hardware-attested enclaves |
| **Plaintext to ordinary worker** | **FORBIDDEN ALWAYS** | Rejected structurally at protocol & scheduler level | N/A |
| **Reconstruction at coordinator** | **FORBIDDEN ALWAYS** | Coordinator only relays Noise_NK ciphertext; holds no client keys | N/A |
| **`crypto_only` falling back to `tee`** | **FORBIDDEN ALWAYS** | Rejected by `PrivacyPolicy::allows_backend()` | N/A |
| **`tee_attested` accepting `dev-unattested-local`** | **FORBIDDEN ALWAYS** | Rejected fail-closed by `TeePolicy::strict()` | N/A |

---

## 6. Adaptive Per-Shard Planner Cost Model

For a model partitioned into shards $S_0, S_1, \dots, S_{m-1}$ (layer ranges `[a_i, b_i)`), the scheduler scores each policy-permitted execution backend $B \in \{\text{shamir}, \text{ring32}, \text{ring32-gpu}, \text{tee-shard}\}$ on shard $S_i$ using an explicit analytical latency model (per generated token):

$$\text{Cost}(S_i, B) = N_{\text{rounds}}(S_i, B) \cdot \left(\text{RTT}_{\text{anchor}}(S_i, B) + \text{Compute}(S_i, B) + \text{Wire}(S_i, B)\right) + \text{Verify}(S_i, B) + \text{ColdPenalty}(S_i, B)$$

Where:
- $N_{\text{rounds}}(S_i, \text{tee-shard}) = 1$ (entire shard `[a_i..b_i)` runs in 1 WAN RTT!) vs. $4 \cdot (b_i - a_i)$ for unfused `shamir` / `ring32` / `ring32-gpu`.
- $\text{RTT}_{\text{anchor}}$ uses the lowest-RTT operator's measured latency (far seed parties hide RTT via `seed prefetching`, bounded only by `compute_ms + transfer_ms`).
- $\text{Compute}(S_i, \text{ring32})$ applies measured Ring32 speedup (`~0.42×` CPU compute vs Shamir; `ring32-gpu` further discounts compute on discrete/Metal GPUs with sufficient VRAM).
- $\text{Wire}(S_i, \text{ring32})$ reflects exact 32-bit wire payload (`~0.68×` Shamir bytes).
- $\text{ColdPenalty}$ heavily prefers warm resident shards (never making users wait for cold shard fetches when warm workers exist).

For `security_mode = "auto"` with `privacy_policy = "crypto_only"`, the planner automatically selects `ring32` / `ring32-gpu` when 2 operator-distinct `ring:u32` workers minimize estimated latency, falling back seamlessly to `shamir` on legacy v0.3.0 fleets. Under `privacy_policy = "any_approved"`, the planner can combine a verified `tee-shard` for high-layer-count shards with `ring32` / `ring32-gpu` / `shamir` for other shards, cutting WAN round trips proportionally to the layers served by the TEE shard while preserving explicit, auditable privacy boundaries.
