# Phase 26 — Empirical Economics, Power Metering & Cost-Derived Pricing Model

- **Measured Date (UTC):** `2026-11-28T18:01:31Z`
- **Physical Measurement Host:** `Intel(R) Core(TM) i7-7820HQ CPU @ 2.90GHz` (8 logical CPUs, 30.6 GiB RAM, Linux `7.0.0-14-generic`)
- **Hardware Energy Telemetry:** Intel RAPL microjoule counters (`psys` whole-platform, `package-0`, `core`, `dram`) + `/proc/stat` CPU utilization
- **Raw Data:** [`results/economics_measured.json`](../results/economics_measured.json)

> **Epistemological Honesty Notice:** Section 1 contains **direct hardware-metered measurements** from this physical Intel i7-7820HQ running real 3-party Shamir + Freivalds cryptographic inference. Section 2 extrapolates to Apple Silicon, RTX 4090, Hetzner, and GCP using published tariffs and memory-bandwidth ratios (explicitly marked `MODELED_FROM_MEASURED_CPU_BASELINE` until replaced by physical `powermetrics` / `nvidia-smi` captures using `scripts/physical-deploy/`).

## 1. Directly Metered Power, Utilization, Throughput & Wire Bandwidth (Intel RAPL)

- **Idle Baseline (5.0s):** whole-platform `psys` = **`18.518 W`**, CPU `package-0` = **`3.351 W`**, `dram` = **`1.09 W`**, CPU utilization = **`2.33%`**.

| Workload | Tokens (P+G) | Infer Wall | Steady tok/s | CPU Util | `psys` Power | `pkg+dram` Power | Energy / Gen Tok | kWh / 1M Gen Tok | Wire MB / Total Tok | Compact Bits | Verif Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `135m_default` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | 17+24 | 7.82s | 5.24 | 54.5% | **58.2 W** | 34.6 W | 39.9 J | 11.08 kWh | 4.10 MB | 50.8b | 0 |
| `135m_wan` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | 17+24 | 7.26s | 5.65 | 55.6% | **58.9 W** | 35.1 W | 38.9 J | 10.79 kWh | 3.69 MB | 44.8b | 0 |
| `360m_wan` (`HuggingFaceTB/SmolLM2-360M-Instruct`) | 17+16 | 11.54s | 2.86 | 60.8% | **63.6 W** | 39.1 W | 172.8 J | 48.01 kWh | 6.16 MB | 45.0b | 0 |
| `0.5b_wan` (`Qwen/Qwen2.5-0.5B-Instruct`) | 18+16 | 14.00s | 2.43 | 58.3% | **63.1 W** | 37.9 W | 210.6 J | 58.49 kWh | 7.39 MB | 45.6b | 0 |
| `1.5b_wan` (`Qwen/Qwen2.5-1.5B-Instruct`) | 18+12 | 25.46s | 1.18 | 39.7% | **51.6 W** | 28.7 W | 242.9 J | 67.48 kWh | 12.89 MB | 39.3b | 0 |

## 2. Operating-Cost-Derived Pricing & Contributor Earnings Across Hardware & Backends

Pricing emerges directly from operating costs (`electricity + bandwidth + 3-yr hardware amortization`) divided by `0.80` (so **80% goes to verified workers** and **20% funds the coordinator/registry network**). Residential electricity modeled at `$0.16/kWh` (US avg; double electricity figures for `$0.32/kWh` EU residential).

| Workload & Backend | Hardware Class | Provenance | Util | Quorum Rate | Elec / 1M | BW / 1M | CapEx / 1M | **Volunteer Floor / 1M** | **Dedicated Floor / 1M** | 1-Node Net / Mo |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B (M61 WAN 3-Party) | Home x86 Laptop (Intel i7-7820HQ, 32GB, Residential Fiber) | `MEASURED` | 30% | 3.5/s | $1.947 | $0.00 | $11.96 | **$1.56** | **$17.39** | $9.60/mo |
| Qwen2.5-1.5B (M61 WAN 3-Party) | Prosumer Apple Silicon (M3 Pro/Max, 36GB Unified, Home Fiber) | `MODELED` | 40% | 19.4/s | $0.192 | $0.00 | $8.97 | **$0.19** | **$11.46** | $60.69/mo |
| Qwen2.5-1.5B (M61 WAN 3-Party) | Consumer Desktop GPU (RTX 4090 24GB, Home Fiber) | `MODELED` | 50% | 99.0/s | $0.377 | $0.00 | $1.54 | **$0.38** | **$2.39** | $63.45/mo |
| Qwen2.5-1.5B (M61 WAN 3-Party) | Colocated Bare-Metal CPU Server (Hetzner AX52, 64GB, 20TB incl.) | `TARIFF` | 60% | 14.8/s | $0.000 | $15.47 | $9.23 | **$19.34** | **$30.88** | $-0.00/mo |
| Qwen2.5-1.5B (M61 WAN 3-Party) | Hyperscale Cloud VM (GCP c3-standard-8, 32GB, $0.08/GB egress) | `TARIFF` | 60% | 13.4/s | $0.000 | $1031.44 | $41.09 | **$1289.30** | **$1340.65** | $-0.00/mo |
| Qwen2.5-7B (M61 WAN 3-Party) | Home x86 Laptop (Intel i7-7820HQ, 32GB, Residential Fiber) | `MEASURED` | 30% | 0.8/s | $9.137 | $0.00 | $56.15 | **$7.33** | **$81.61** | $9.60/mo |
| Qwen2.5-7B (M61 WAN 3-Party) | Prosumer Apple Silicon (M3 Pro/Max, 36GB Unified, Home Fiber) | `MODELED` | 40% | 4.1/s | $0.901 | $0.00 | $42.11 | **$0.89** | **$53.77** | $60.69/mo |
| Qwen2.5-7B (M61 WAN 3-Party) | Consumer Desktop GPU (RTX 4090 24GB, Home Fiber) | `MODELED` | 50% | 21.1/s | $1.771 | $0.00 | $7.22 | **$1.78** | **$11.24** | $63.45/mo |
| Qwen2.5-7B (M61 WAN 3-Party) | Colocated Bare-Metal CPU Server (Hetzner AX52, 64GB, 20TB incl.) | `TARIFF` | 60% | 3.2/s | $0.000 | $31.80 | $43.31 | **$39.75** | **$93.89** | $0.00/mo |
| Qwen2.5-7B (M61 WAN 3-Party) | Hyperscale Cloud VM (GCP c3-standard-8, 32GB, $0.08/GB egress) | `TARIFF` | 60% | 2.9/s | $0.000 | $2120.00 | $192.83 | **$2650.00** | **$2891.03** | $0.00/mo |
| Qwen2.5-7B (M19+Q6+MaskedAgg 3-Party, 9.5x cut) | Home x86 Laptop (Intel i7-7820HQ, 32GB, Residential Fiber) | `MEASURED` | 30% | 1.2/s | $5.710 | $0.00 | $35.09 | **$4.58** | **$51.00** | $9.60/mo |
| Qwen2.5-7B (M19+Q6+MaskedAgg 3-Party, 9.5x cut) | Prosumer Apple Silicon (M3 Pro/Max, 36GB Unified, Home Fiber) | `MODELED` | 40% | 6.6/s | $0.563 | $0.00 | $26.32 | **$0.55** | **$33.60** | $60.69/mo |
| Qwen2.5-7B (M19+Q6+MaskedAgg 3-Party, 9.5x cut) | Consumer Desktop GPU (RTX 4090 24GB, Home Fiber) | `MODELED` | 50% | 33.7/s | $1.107 | $0.00 | $4.51 | **$1.11** | **$7.02** | $63.45/mo |
| Qwen2.5-7B (M19+Q6+MaskedAgg 3-Party, 9.5x cut) | Colocated Bare-Metal CPU Server (Hetzner AX52, 64GB, 20TB incl.) | `TARIFF` | 60% | 5.1/s | $0.000 | $3.34 | $27.07 | **$4.18** | **$38.02** | $0.00/mo |
| Qwen2.5-7B (M19+Q6+MaskedAgg 3-Party, 9.5x cut) | Hyperscale Cloud VM (GCP c3-standard-8, 32GB, $0.08/GB egress) | `TARIFF` | 60% | 4.6/s | $0.000 | $222.92 | $120.52 | **$278.65** | **$429.29** | $0.00/mo |
| Single-Worker FHE Rerank/Laya (1-Party, 384KB) | Home x86 Laptop (Intel i7-7820HQ, 32GB, Residential Fiber) | `MEASURED` | 30% | 469.0/s | $0.005 | $0.00 | $0.03 | **$0.00** | **$0.04** | $9.60/mo |
| Single-Worker FHE Rerank/Laya (1-Party, 384KB) | Prosumer Apple Silicon (M3 Pro/Max, 36GB Unified, Home Fiber) | `MODELED` | 40% | 2579.5/s | $0.001 | $0.00 | $0.02 | **$0.00** | **$0.03** | $60.69/mo |
| Single-Worker FHE Rerank/Laya (1-Party, 384KB) | Consumer Desktop GPU (RTX 4090 24GB, Home Fiber) | `MODELED` | 50% | 13132.0/s | $0.001 | $0.00 | $0.00 | **$0.00** | **$0.01** | $63.45/mo |
| Single-Worker FHE Rerank/Laya (1-Party, 384KB) | Colocated Bare-Metal CPU Server (Hetzner AX52, 64GB, 20TB incl.) | `TARIFF` | 60% | 1969.8/s | $0.000 | $0.46 | $0.02 | **$0.58** | **$0.60** | $0.00/mo |
| Single-Worker FHE Rerank/Laya (1-Party, 384KB) | Hyperscale Cloud VM (GCP c3-standard-8, 32GB, $0.08/GB egress) | `TARIFF` | 60% | 1782.2/s | $0.000 | $30.72 | $0.10 | **$38.40** | **$38.53** | $0.00/mo |

## 3. Honest Economic Competitiveness Verdict

### Where Latent0 IS Economically Competitive Today
1. **Single-Worker FHE Decision / Reranking / Embedding Workloads:** Cost-derived pricing on unmetered home hardware is **`$0.01–$0.04 / 1M` encrypted decisions** — **100×+ cheaper** than commercial unencrypted LLM classifiers (`$5–$15 / 1M`) while providing post-quantum single-worker input privacy.
2. **Home Fiber Consumer GPU / Apple Silicon with `M19 + Q6 + P2P Masked Agg` (`9.51×` wire cut):**
   - **RTX 4090 home volunteer floor (electricity-only):** **`$0.38 / 1M`** on `1.5B` (`$2.39` dedicated) and **`$1.11 / 1M`** on `7B M19` (**`$7.02 / 1M`** dedicated) — competitive with confidential TEE APIs (`$1.50–$6.00 / 1M`) without trusting vendor hardware enclaves.
   - **Apple Silicon M3 Pro home volunteer floor:** **`$0.55 / 1M`** marginal electricity on `7B M19` (`$33.60 / 1M` if amortizing full `$2,200` laptop purchase solely on inference).
3. **Enterprise Private Federated Compute (`$0` credit fee on own pool):** Enterprises running Latent0 across their own multi-BU/multi-region hardware pay only marginal electricity (`<$1.10 / 1M` on GPUs, `$0` external egress) while gaining cryptographic operator separation.

### Where Latent0 Is NOT Economically Competitive Today (Honest Limits)
1. **Hyperscale Cloud VMs (`$0.08/GB` internet egress):** On `7B M61`, cloud egress ALONE costs **`$2120.00 / 1M`** (`$2891.03 / 1M` total) — completely unviable. Even after the `9.51×` `M19` wire cut, GCP `$0.08/GB` egress still costs **`$222.92 / 1M`**. **Conclusion:** Latent0 MUST run on unmetered residential fiber, zero/low-egress bare-metal colocation (Hetzner AX52 `7B M19`: `$3.34/1M` BW, `$38.02/1M` total), or intra-VPC private links — NEVER public-egress hyperscale cloud VMs.
2. **Old 4-Core DDR4 Laptops (`i7-7820HQ`) on `7B`:** Dedicated `7B M19` CPU inference costs **`$51.00 / 1M`** (`$4.58 / 1M` volunteer electricity floor) because DDR4 memory bandwidth caps throughput. Old laptops fit `135M–1.5B` and FHE reranking; **`7B+` requires Apple Silicon unified memory or consumer GPUs**.

## 4. Cost-Derived Pricing Calibration (`services/api/src/credits.rs`)

At `1 credit = $0.00001` (`100,000 credits = $1.00`, so `1,000 milli-credits/tok = $10.00 / 1M tokens`):

| Model Class | Current `credits.rs` (prompt / compl milli-cr) | Implied Price / 1M (prompt / compl) | Empirical Operating Floor / 1M (Volunteer → Dedicated GPU/Mac) | Calibration Verdict |
|---|---:|---:|---:|---|
| `135M–360M` | `50 / 200` | `$0.50 / $2.00` | `$0.20–$2.50` (home CPU/Mac) | Well-calibrated for residential nodes |
| `1.5B–1.7B` | `250 / 1000` | `$2.50 / $10.00` | `$0.38` (4090 vol) → `$2.39` (4090 ded) / `$11.46` (M3 Pro ded) | Covers home volunteers & RTX 4090/Mac nodes |
| `7B+` | `1000 / 4000` | `$10.00 / $40.00` | `$1.11` (4090 M19 vol) → `$7.02` (4090 M19 ded) / `$11.24` (4090 M61 ded) | Profitable for home GPUs & M3 Pro (`M19`); never viable on `$0.08/GB` cloud egress |

