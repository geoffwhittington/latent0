#!/usr/bin/env python3
"""Decode-speed estimates for the hosted secret-sharing tier, from SmolLM2-135M up to GLM-5.3.

Estimates, not measurements. Anchors (results/precompute.md, results/gpu-backend-analysis.md):
  - CPU exact kernel: 9.3 G weight·tokens/s on 2 threads of an i7-7820HQ (flat over width 1-16)
  - GPU exact kernel (16 f32 FMAs per weight·token): measured Intel HD 630 3.0-3.8 G/s; the
    model "f32 FMA peak / 16 x 25%" gives 3.4 G/s for it, and is used for other GPUs
  - protocol CPU per round ~0.6 ms; rounds per pass 2L+1 (fused) or 2L (attention on the API)
  - precompute: round latency = nearest worker; seed workers only need throughput

Usage: scripts/estimate-speed.py [--far-rtt-ms 200] [--near-rtt-ms 1] [--width 8] [--tokens-per-pass 4]
"""
import argparse
import math

GB = 1e9

# (name, layers, dense MLP weights/token, MoE: (moe_layers, active experts incl. shared,
#  all experts incl. shared, weights per expert), attention weights per row on the API,
#  total params, fused?)
def dense(name, L, d, inter, heads, kv, hd=None, params=None, fused=False):
    hd = hd or d // heads
    qd, kvd = heads * hd, kv * hd
    attn = L * (d * (qd + 2 * kvd) + qd * d)
    mlp = L * 3 * d * inter
    return dict(name=name, L=L, mlp=mlp, moe=None, attn=attn, params=params or (attn + mlp), fused=fused)


def moe(name, L, dense_layers, d, inter, mi, experts, topk, shared, attn, params):
    per_expert = 3 * d * mi
    return dict(
        name=name,
        L=L,
        mlp=dense_layers * 3 * d * inter,
        moe=(L - dense_layers, topk + shared, experts + shared, per_expert),
        attn=attn,
        params=params,
        fused=False,
    )


MODELS = [
    dense("SmolLM2-135M", 30, 576, 1536, 9, 3, params=0.135e9, fused=True),
    dense("Qwen2.5-0.5B", 24, 896, 4864, 14, 2, params=0.49e9, fused=True),
    dense("Qwen2.5-1.5B", 28, 1536, 8960, 12, 2, params=1.54e9, fused=True),
    dense("Qwen2.5-7B", 28, 3584, 18944, 28, 4, params=7.6e9),
    dense("Qwen2.5-32B", 64, 5120, 27648, 40, 8, params=32.8e9),
    dense("Qwen2.5-72B", 80, 8192, 29568, 64, 8, params=72.7e9),
    # GLM-4.5-Air: 96 heads x 128, 8 kv heads
    moe("GLM-4.5-Air (106B MoE)", 46, 1, 4096, 10944, 1408, 128, 8, 1, attn=46 * (4096 * (12288 + 2 * 1024) + 12288 * 4096), params=106e9),
    # GLM-5.3: MLA (stage 1 6144x2624, o 16384x6144, expansions q_b 2048x16384, kv_b 512x28672)
    moe("GLM-5.3 (744B MoE)", 78, 3, 6144, 12288, 2048, 256, 8, 1, attn=78 * (6144 * 2624 + 16384 * 6144 + 2048 * 16384 + 512 * 28672), params=744e9),
]

# worker / API throughputs, G weight·tokens/s (exact field kernel) -- estimates unless noted
HW = {
    "laptop CPU, 2 thr (measured)": 9.3,
    "M1 Max CPU": 40.0,
    "server CPU 32 cores": 120.0,
    "M1 Max GPU (exact f32 kernel)": 10.4e3 / 2 / 16 * 0.25,
    "RTX 4090 (exact f32 kernel)": 82.6e3 / 2 / 16 * 0.25,
    "H100 (exact f32 kernel)": 67e3 / 2 / 16 * 0.25,
    "H100 int8 tensor-core kernel (not built)": 13000.0,
}


def per_token_weights(m, private_moe):
    """Weight·tokens one party multiplies per generated token (workers do the MLP / experts)."""
    w = m["mlp"]
    if m["moe"]:
        layers, active, total, per = m["moe"]
        w += layers * (total if private_moe else active) * per
    if m["fused"]:
        # fused dense rounds: workers also do QKV/O plus the two product matrices (~1.7x params)
        w = 1.7 * m["params"]
    return w


def rounds(m):
    return 2 * m["L"] + (1 if m["fused"] else 0)


def bytes_per_party(m, q4):
    return m["params"] * (0.56 if q4 else (3.4 if m["fused"] else 2.0))


FAR_RTT_S = 0.2


def far_rtt_s(rtt_s):
    return rtt_s


def pass_time(m, w, rtt_s, t_near, n_near, t_seed, n_seed, t_api, private_moe, precompute=True, draft_s=0.0):
    wt = per_token_weights(m, private_moe) * w
    near = wt / (t_near * GB * n_near)            # near party's cells split the rows (slices)
    seed = wt / (t_seed * GB * n_seed)            # seed parties pipeline (prefetch) across their machines
    api = 0.0 if m["fused"] else m["attn"] * w / (t_api * GB)
    draft = (w - 1) * draft_s
    if not precompute:
        return rounds(m) * (far_rtt_s(rtt_s) + 0.6e-3) + draft + max(near, seed) + api
    # sparse MoE expert rounds cannot be precomputed (the routed experts are only known after the
    # router): they wait for every party, i.e. the far round trip
    far_rounds = 2 * m["moe"][0] if (m["moe"] and not private_moe) else 0
    latency = (rounds(m) - far_rounds) * (rtt_s + 0.6e-3) + far_rounds * (FAR_RTT_S + 0.6e-3) + draft
    return max(latency + max(near, seed if far_rounds else 0) + api, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--far-rtt-ms", type=float, default=200)
    ap.add_argument("--near-rtt-ms", type=float, default=1)
    ap.add_argument("--width", type=int, default=8, help="speculative pass width (k+1)")
    ap.add_argument("--tokens-per-pass", type=float, default=4, help="accepted tokens per pass at that width")
    ap.add_argument("--ram-gb", type=float, default=48, help="usable RAM per CPU worker machine")
    ap.add_argument("--vram-gb", type=float, default=24, help="usable memory per GPU worker")
    ap.add_argument("--draft-ms", type=float, default=3, help="API time per drafted token (small draft / MTP)")
    a = ap.parse_args()
    far, near = a.far_rtt_ms / 1e3, a.near_rtt_ms / 1e3
    global FAR_RTT_S
    FAR_RTT_S = far
    w, T = a.width, a.tokens_per_pass
    cpu, gpu, api_cpu, api_gpu = HW["M1 Max CPU"], HW["RTX 4090 (exact f32 kernel)"], HW["server CPU 32 cores"], 5000.0
    print(f"far RTT {a.far_rtt_ms:.0f} ms, near RTT {a.near_rtt_ms:.0f} ms, width {w}, {T} tokens/pass\n")
    d = a.draft_ms / 1e3
    print("| model | rounds/pass | weights/token/party | machines/party CPU / GPU | A: all far, CPU | B: 1 near CPU party + far CPU seeds | C: near GPU party, far CPU seeds | D: all parties GPU | GPU speed-up (D/B) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODELS:
        for private in ([False, True] if m["moe"] else [False]):
            q4 = bool(m["moe"])
            n_cpu = max(1, math.ceil(bytes_per_party(m, q4) / (a.ram_gb * GB)))
            n_gpu = max(1, math.ceil(bytes_per_party(m, q4) / (a.vram_gb * GB)))
            A = T / pass_time(m, w, far, cpu, n_cpu, cpu, n_cpu, api_cpu, private, precompute=False, draft_s=d)
            B = T / pass_time(m, w, near, cpu, n_cpu, cpu, n_cpu, api_cpu, private, draft_s=d)
            C = T / pass_time(m, w, near, gpu, n_gpu, cpu, n_cpu, api_gpu, private, draft_s=d)
            D = T / pass_time(m, w, near, gpu, n_gpu, gpu, n_gpu, api_gpu, private, draft_s=d)
            name = m["name"] + ((" private experts" if private else " sparse (routing visible)") if m["moe"] else "")
            print(f"| {name} | {rounds(m)} | {per_token_weights(m, private) / 1e9:.2f} B | {n_cpu} / {n_gpu} | {A:.2f} | {B:.2f} | {C:.2f} | {D:.2f} | {D / B:.1f}x |")
    print("\ntok/s, decode. CPU worker = M1 Max class, GPU worker = RTX 4090 class (exact f32 kernel, 24 GB),")
    print("API = 32-core server CPU (B) or a GPU (C, D). MoE weights q4 (0.56 B/weight); dense 16-bit.")
    print("\nworker throughput assumptions (G weight·tokens/s):")
    for k, v in HW.items():
        print(f"  {k}: {v:.1f}")


if __name__ == "__main__":
    main()
