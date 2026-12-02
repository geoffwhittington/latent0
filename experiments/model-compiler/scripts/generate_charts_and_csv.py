#!/usr/bin/env python3
"""Export machine-readable CSV tables and crisp SVG visualizations from benchmark JSONs.
Uses Python 3 standard library only (zero external dependencies).
"""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def export_csvs():
    # 1. Weight analysis CSV
    wa = json.loads((RES / "weight_analysis.json").read_text())
    with (RES / "weight_analysis.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "matrix", "model_id", "rows", "cols", "q4_entropy_bits", "zero_freq_pct",
            "zstd_split_ratio", "ctrl_zstd_split_ratio", "u4_excess_vs_random_pct",
            "bf16_split_ratio", "svd_energy_10pct", "svd_energy_25pct", "svd_energy_50pct",
            "q4_quant_rel_l2", "f32_sha256", "q4_sha256",
        ])
        for m in wa["matrices"]:
            r4 = next(r for r in m["repetitions"] if r["block_len"] == 4)
            w.writerow([
                m["name"], m["model_id"], m["rows"], m["cols"],
                f"{m['q4_shannon_entropy_bits']:.4f}", f"{m['q4_zero_freq']*100:.2f}",
                f"{m['codecs']['zstd_split_ratio']:.4f}", f"{m['codecs']['ctrl_zstd_split_ratio']:.4f}",
                f"{r4['excess_duplication_vs_random']*100:.2f}",
                f"{m['codecs']['zstd_bf16_split_ratio']:.4f}",
                f"{m['svd']['energy_at_10pct_rank']:.4f}",
                f"{m['svd']['energy_at_25pct_rank']:.4f}",
                f"{m['svd']['energy_at_50pct_rank']:.4f}",
                f"{m['q4_quant_rel_l2']:.5f}",
                m["f32_sha256"][:16], m["q4_sha256"][:16],
            ])

    # 2. Baselines CSV
    bl = json.loads((RES / "baselines.json").read_text())
    with (RES / "baselines.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = [
            "matrix", "backend", "rows", "cols", "batch", "threads", "cache_mode",
            "bytes", "bits_per_weight", "median_us", "p95_us", "cv_pct",
            "eff_bw_gbs", "eff_gops", "rel_l2_vs_fp32", "rel_l2_vs_q4", "classification",
        ]
        w.writerow(cols)
        for r in bl:
            w.writerow([r.get(c, "") for c in cols])

    # 3. Unified Experiment A-E summary CSV
    with (RES / "all_experiments_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "experiment", "matrix", "backend", "bytes", "size_ratio_vs_q4",
            "median_us", "speedup_vs_q4", "rel_l2_vs_fp32", "rel_l2_vs_q4",
            "compile_ms", "classification",
        ])
        for r in json.loads((RES / "exp_a.json").read_text()):
            w.writerow([
                "ExpA", r["tag"], "arith_native_c_b1", r["text_bytes"],
                f"{r['code_expansion_vs_q4']:.2f}", f"{r['native_b1_warm_us']:.2f}",
                f"{r['speedup_native_b1_vs_q4_warm']:.3f}", "", f"{r['native_rel_l2_vs_q4_q8']:.5f}",
                f"{r['clang_compile_ms']:.1f}", "EXACT_Q4Q8",
            ])
            w.writerow([
                "ExpA", r["tag"], "arith_native_avx2_b8_per_vec", r["text_bytes"],
                f"{r['code_expansion_vs_q4']:.2f}", f"{r['native_b8_per_vec_us']:.2f}",
                f"{r['speedup_native_b8_per_vec_vs_q4_warm']:.3f}", "", f"{r['native_rel_l2_vs_q4_q8']:.5f}",
                f"{r['clang_compile_ms']:.1f}", "EXACT_Q4Q8",
            ])
        eb = json.loads((RES / "exp_b.json").read_text())["benchmarks"]
        q4_times = {r["matrix"]: r["median_us"] for r in eb if r["backend"] == "q4_0_q8_0_avx2"}
        for r in eb:
            sp = q4_times[r["matrix"]] / r["median_us"]
            w.writerow([
                "ExpB", r["matrix"], r["backend"], r["bytes"], f"{r['size_ratio_vs_q4']:.3f}",
                f"{r['median_us']:.2f}", f"{sp:.3f}", f"{r['rel_l2_vs_fp32']:.4f}",
                f"{r.get('rel_l2_vs_q4', '')}", f"{r.get('compile_ms', 0):.1f}", r["classification"],
            ])
        for r in json.loads((RES / "exp_c.json").read_text()):
            if r.get("threads", 1) != 1 and "lm_head" not in r["matrix"] and "exact_fp" not in r["backend"]:
                continue
            sp = r.get("speedup_vs_q4", r.get("speedup_vs_q4_1t", r.get("speedup_vs_latent0_q4_fp", 0)))
            w.writerow([
                "ExpC", r["matrix"], r["backend"], r["bytes"],
                f"{r.get('bpw', 4.5)/4.5:.3f}", f"{r['median_us']:.2f}", f"{sp:.3f}",
                f"{r.get('rel_l2_vs_fp32', '')}", f"{r.get('rel_l2_vs_q4q8', r.get('rel_l2_vs_q4', ''))}",
                "0.0", r["classification"],
            ])
        ed = json.loads((RES / "exp_d.json").read_text())["dense_factorization"]
        for r in ed:
            w.writerow([
                "ExpD", r["matrix"], r["backend"], r["bytes"], f"{r['size_ratio_vs_q4']:.3f}",
                f"{r['median_us']:.2f}", f"{r['speedup_vs_q4']:.3f}",
                f"{r['rel_l2_vs_fp32']:.4f}", "", f"{r['compile_ms']:.1f}", r["classification"],
            ])
        ee = json.loads((RES / "exp_e.json").read_text())
        for m in ee:
            q4_b = m["q4_bytes"]
            q4_t = next(c["measured_latency_us"] for c in m["candidates"] if c["backend_name"] == "q4_0_q8_0_avx2")
            for c in m["candidates"]:
                w.writerow([
                    "ExpE_RealAct", m["matrix"], c["backend_name"], c["memory_bytes"],
                    f"{c['memory_bytes']/q4_b:.3f}", f"{c['measured_latency_us']:.2f}",
                    f"{q4_t/c['measured_latency_us']:.3f}", f"{c['numerical_error_vs_fp32']:.4f}",
                    f"{c['numerical_error_vs_q4']:.5f}", f"{c['compilation_cost_ms']:.1f}",
                    "EXACT_Q4Q8" if c["exact_to_q4"] else "APPROXIMATE",
                ])

    print("Exported CSVs: weight_analysis.csv, baselines.csv, all_experiments_summary.csv")


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="background:#0f172a;font-family:system-ui,-apple-system,sans-serif">',
        f'  <text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="700">{title}</text>',
        f'  <text x="28" y="54" fill="#94a3b8" font-size="12">{subtitle}</text>',
    ]


def plot_fig1_weight_structure():
    wa = json.loads((RES / "weight_analysis.json").read_text())["matrices"]
    w, h = 920, 440
    lines = svg_header(
        w, h,
        "Fig 1. Weight Structure Across Real Transformer Layers (SmolLM2-135M & Granite-1B-MoE)",
        "Left: SVD energy captured at 25% rank (strong low-rank in early attention vs near-full-rank MLPs) | Right: Q4 block-4 duplication vs matched-marginal random control",
    )

    # Left panel: horizontal bar chart of SVD@25%
    lx0, ly0, lw = 190, 88, 250
    row_h = 28
    lines.append(f'  <text x="{lx0}" y="76" fill="#e2e8f0" font-size="12" font-weight="600">SVD Energy @ 25% Rank (%)</text>')
    for i, m in enumerate(wa):
        y = ly0 + i * row_h
        val = m["svd"]["energy_at_25pct_rank"] * 100.0
        bw = val / 100.0 * lw
        color = "#38bdf8" if ("q_proj" in m["name"] or "k_proj" in m["name"]) else ("#a78bfa" if "moe" in m["name"] else "#f59e0b")
        label = m["name"].replace("smol135m_", "").replace("granite1b_", "g1b_")
        lines.append(f'  <text x="{lx0-8}" y="{y+14}" fill="#cbd5e1" font-size="11" text-anchor="end">{label}</text>')
        lines.append(f'  <rect x="{lx0}" y="{y+2}" width="{bw:.1f}" height="16" rx="3" fill="{color}"/>')
        lines.append(f'  <text x="{lx0+bw+6:.1f}" y="{y+14}" fill="#f8fafc" font-size="11">{val:.1f}%</text>')

    # Right panel: excess d=4 duplication vs random control (all negative!)
    rx0, rw = 690, 180
    lines.append(f'  <text x="{rx0-120}" y="76" fill="#e2e8f0" font-size="12" font-weight="600">Block-4 Duplication vs Matched Random Control (%)</text>')
    lines.append(f'  <line x1="{rx0}" y1="{ly0-4}" x2="{rx0}" y2="{ly0 + len(wa)*row_h}" stroke="#64748b" stroke-width="1.5"/>')
    lines.append(f'  <text x="{rx0}" y="{ly0 + len(wa)*row_h + 16}" fill="#94a3b8" font-size="10" text-anchor="middle">0% (i.i.d. random)</text>')
    for i, m in enumerate(wa):
        y = ly0 + i * row_h
        r4 = next(r for r in m["repetitions"] if r["block_len"] == 4)
        ex = r4["excess_duplication_vs_random"] * 100.0  # negative
        bw = min(abs(ex) / 10.0 * rw, rw)
        bx = rx0 - bw if ex < 0 else rx0
        lines.append(f'  <rect x="{bx:.1f}" y="{y+2}" width="{bw:.1f}" height="16" rx="3" fill="#f43f5e"/>')
        lines.append(f'  <text x="{bx-6:.1f}" y="{y+14}" fill="#fda4af" font-size="11" text-anchor="end">{ex:+.2f}%</text>')
        lines.append(f'  <text x="{rx0+10}" y="{y+14}" fill="#94a3b8" font-size="10">H={m["q4_shannon_entropy_bits"]:.2f}b</text>')

    lines.append("</svg>")
    (RES / "fig1_weight_structure.svg").write_text("\n".join(lines))


def plot_fig2_exp_a_icache():
    ea = json.loads((RES / "exp_a.json").read_text())
    w, h = 860, 400
    lines = svg_header(
        w, h,
        "Fig 2. Experiment A: Native Compiled Arithmetic Code Explosion & L1i/L2 I-Cache Cliff",
        "Straight-line CSD+CSE compiled C (.so via clang -O2 -march=native) vs AVX2 Q4_0 x Q8_0 on Intel i7-7820HQ (32 KiB L1i, 256 KiB L2)",
    )

    # Left: Code expansion (.text bytes vs Q4 bytes, log scale)
    x0, y0, pw, ph = 80, 95, 330, 230
    lines.append(f'  <text x="{x0}" y="82" fill="#e2e8f0" font-size="12" font-weight="600">Compiled .text Size vs Q4 Data Size (Bytes, Log10)</text>')
    lines.append(f'  <line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#475569"/>')
    lines.append(f'  <line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#475569"/>')

    # L1i & L2 threshold lines
    for name, bval, col in [("L1i = 32 KiB", 32768, "#fbbf24"), ("L2 = 256 KiB", 262144, "#fb7185")]:
        ly = y0 + ph - ((math.log10(bval) - 2.5) / 4.0) * ph
        lines.append(f'  <line x1="{x0}" y1="{ly:.1f}" x2="{x0+pw}" y2="{ly:.1f}" stroke="{col}" stroke-dasharray="5,4" stroke-width="1"/>')
        lines.append(f'  <text x="{x0+pw-4}" y="{ly-4:.1f}" fill="{col}" font-size="10" text-anchor="end">{name}</text>')

    step = pw / len(ea)
    for i, r in enumerate(ea):
        gx = x0 + i * step + 18
        h_q4 = ((math.log10(r["q4_bytes"]) - 2.5) / 4.0) * ph
        h_tx = ((math.log10(r["text_bytes"]) - 2.5) / 4.0) * ph
        lines.append(f'  <rect x="{gx:.1f}" y="{y0+ph-h_q4:.1f}" width="22" height="{h_q4:.1f}" rx="2" fill="#38bdf8"/>')
        lines.append(f'  <rect x="{gx+26:.1f}" y="{y0+ph-h_tx:.1f}" width="22" height="{h_tx:.1f}" rx="2" fill="#f43f5e"/>')
        lines.append(f'  <text x="{gx+37:.1f}" y="{y0+ph-h_tx-5:.1f}" fill="#fda4af" font-size="10" text-anchor="middle">{r["code_expansion_vs_q4"]:.0f}x</text>')
        lbl = r["tag"].replace("L0_q_", "").replace("L0_v_", "")
        lines.append(f'  <text x="{gx+24:.1f}" y="{y0+ph+16}" fill="#cbd5e1" font-size="10" text-anchor="middle">{lbl}</text>')
    lines.append(f'  <rect x="{x0}" y="356" width="12" height="12" fill="#38bdf8"/><text x="{x0+18}" y="366" fill="#cbd5e1" font-size="11">Q4_0 Data Bytes</text>')
    lines.append(f'  <rect x="{x0+135}" y="356" width="12" height="12" fill="#f43f5e"/><text x="{x0+153}" y="366" fill="#cbd5e1" font-size="11">Compiled .text Machine Code (25x larger!)</text>')

    # Right: Speedup vs Q4_0 AVX2 (Batch=1 vs Batch=8 per vector)
    rx0, rpw = 485, 330
    lines.append(f'  <text x="{rx0}" y="82" fill="#e2e8f0" font-size="12" font-weight="600">Speedup vs Q4_0 x Q8_0 AVX2 (Higher = Faster)</text>')
    lines.append(f'  <line x1="{rx0}" y1="{y0+ph}" x2="{rx0+rpw}" y2="{y0+ph}" stroke="#475569"/>')
    lines.append(f'  <line x1="{rx0}" y1="{y0}" x2="{rx0}" y2="{y0+ph}" stroke="#475569"/>')
    y_1x = y0 + ph - (1.0 / 2.6) * ph
    lines.append(f'  <line x1="{rx0}" y1="{y_1x:.1f}" x2="{rx0+rpw}" y2="{y_1x:.1f}" stroke="#94a3b8" stroke-dasharray="4,4"/>')
    lines.append(f'  <text x="{rx0+rpw-4}" y="{y_1x-4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">1.0x (Q4_0 AVX2)</text>')

    for i, r in enumerate(ea):
        gx = rx0 + i * step + 18
        s1 = r["speedup_native_b1_vs_q4_warm"]
        s8 = r["speedup_native_b8_per_vec_vs_q4_warm"]
        h1 = min(s1 / 2.6, 1.0) * ph
        h8 = min(s8 / 2.6, 1.0) * ph
        lines.append(f'  <rect x="{gx:.1f}" y="{y0+ph-h1:.1f}" width="22" height="{h1:.1f}" rx="2" fill="#fb923c"/>')
        lines.append(f'  <rect x="{gx+26:.1f}" y="{y0+ph-h8:.1f}" width="22" height="{h8:.1f}" rx="2" fill="#34d399"/>')
        lines.append(f'  <text x="{gx+11:.1f}" y="{y0+ph-h1-4:.1f}" fill="#fdba74" font-size="10" text-anchor="middle">{s1:.2f}x</text>')
        lines.append(f'  <text x="{gx+37:.1f}" y="{y0+ph-h8-4:.1f}" fill="#6ee7b7" font-size="10" text-anchor="middle">{s8:.2f}x</text>')
        lbl = r["tag"].replace("L0_q_", "").replace("L0_v_", "")
        lines.append(f'  <text x="{gx+24:.1f}" y="{y0+ph+16}" fill="#cbd5e1" font-size="10" text-anchor="middle">{lbl}</text>')
    lines.append(f'  <rect x="{rx0}" y="356" width="12" height="12" fill="#fb923c"/><text x="{rx0+18}" y="366" fill="#cbd5e1" font-size="11">Native B=1 (I-cache cliff @ 192x576)</text>')
    lines.append(f'  <rect x="{rx0+220}" y="356" width="12" height="12" fill="#34d399"/><text x="{rx0+238}" y="366" fill="#cbd5e1" font-size="11">Native AVX2 B=8/vec</text>')

    lines.append("</svg>")
    (RES / "fig2_exp_a_icache_cliff.svg").write_text("\n".join(lines))


def plot_fig3_backends_pareto():
    ec = json.loads((RES / "exp_c.json").read_text())
    eb = json.loads((RES / "exp_b.json").read_text())["benchmarks"]
    ed = json.loads((RES / "exp_d.json").read_text())["dense_factorization"]

    # Compare all major backends on `smol135m_L15_gate_proj` (1536x576, 1T warm)
    q4_t = next(r["median_us"] for r in eb if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "q4_0_q8_0_avx2")
    pts = [
        ("Q4_0xQ8_0 AVX2 (Base)", 4.50, 1.00, 0.101, "#94a3b8"),
        ("BP4 Exact i16 AVX2", 4.50, next(r["speedup_vs_q4"] for r in ec if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "bp4_avx2_i16_exact"), 0.107, "#38bdf8"),
        ("BP4 T-MAC i8 AVX2", 4.50, next(r["speedup_vs_q4"] for r in ec if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "bp4_tmac_i8_avx2"), 0.107, "#22d3ee"),
        ("BP3 T-MAC i8 AVX2", 3.50, next(r["speedup_vs_q4"] for r in ec if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "bp3_tmac_i8_avx2"), 0.244, "#34d399"),
        ("BP2 T-MAC i8 AVX2", 2.50, next(r["speedup_vs_q4"] for r in ec if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "bp2_tmac_i8_avx2"), 0.669, "#a3e635"),
        ("VQ 2x4 SIMD AVX2", 2.03, q4_t / next(r["median_us"] for r in eb if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "dict_vq_2x4_avx2"), 0.360, "#c084fc"),
        ("VQ 1x8 (Ditto/PQ)", 2.05, q4_t / next(r["median_us"] for r in eb if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "dict_vq_1x8_d4"), 0.315, "#f472b6"),
        ("AQLM 2x8 (d=8)", 2.10, q4_t / next(r["median_us"] for r in eb if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "dict_aqlm_2x8_d8"), 0.335, "#fb7185"),
        ("Exact Dict d=2", 4.50, q4_t / next(r["median_us"] for r in eb if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "dict_exact_d2"), 0.101, "#f59e0b"),
        ("LowRank Q4 r=256", 2.75, next(r["speedup_vs_q4"] for r in ed if r["matrix"] == "smol135m_L15_gate_proj" and r["backend"] == "lowrank_q4_r256"), 0.504, "#eab308"),
    ]

    w, h = 880, 440
    lines = svg_header(
        w, h,
        "Fig 3. Speedup vs Bits/Weight & Accuracy Across All Experimental Backends (L15 gate_proj 1536x576, 1T)",
        "Bubble position = (Bits/Weight, Speedup vs Q4_0 AVX2). Exact / near-exact methods have RelL2 ~0.10; 2-3 bit uncalibrated methods trade accuracy for speed/size.",
    )
    x0, y0, pw, ph = 85, 85, 560, 290
    lines.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" rx="6"/>')
    # Grid lines
    for bpw in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
        gx = x0 + (bpw - 1.7) / 3.2 * pw
        lines.append(f'  <line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="#334155" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{y0+ph+18}" fill="#94a3b8" font-size="11" text-anchor="middle">{bpw:.1f} bpw</text>')
    for sp in [0.5, 1.0, 1.5, 2.0, 2.5]:
        gy = y0 + ph - (sp / 2.6) * ph
        col = "#94a3b8" if sp == 1.0 else "#334155"
        dash = ' stroke-dasharray="5,4"' if sp == 1.0 else ""
        lines.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="{col}"{dash}/>')
        lines.append(f'  <text x="{x0-8}" y="{gy+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{sp:.1f}x</text>')

    for idx, (name, bpw, sp, err, col) in enumerate(pts):
        px = x0 + (bpw - 1.7) / 3.2 * pw
        py = y0 + ph - (sp / 2.6) * ph
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{col}" stroke="#0f172a" stroke-width="1.5"/>')
        # Legend on right
        ly = 96 + idx * 28
        lines.append(f'  <circle cx="668" cy="{ly}" r="6" fill="{col}"/>')
        lines.append(f'  <text x="680" y="{ly+4}" fill="#e2e8f0" font-size="11">{name}</text>')
        lines.append(f'  <text x="680" y="{ly+16}" fill="#94a3b8" font-size="10">{sp:.2f}x | {bpw:.2f}b | L2={err:.3f}</text>')

    lines.append(f'  <text x="{x0+pw/2}" y="{y0+ph+38}" fill="#cbd5e1" font-size="12" text-anchor="middle">Effective Storage (Bits per Weight, lower = smaller)</text>')
    lines.append("</svg>")
    (RES / "fig3_backends_pareto.svg").write_text("\n".join(lines))


def plot_fig4_full_model():
    fm = json.loads((RES / "full_model.json").read_text())
    entries = [r for r in fm if "profile" in r]
    # Group by 1T & MT decode speed + PPL
    groups = [
        ("FP32 Ref", "fp32_reference_mt", None, "#64748b"),
        ("Uniform Q4", "uniform_q4_mt", "uniform_q4_1t", "#38bdf8"),
        ("Superopt Exact", "superopt_exact_mt", "superopt_exact_1t", "#34d399"),
        ("Superopt Fast", "superopt_fast_mt", "superopt_fast_1t", "#22d3ee"),
        ("Superopt Compact", "superopt_compact_mt", "superopt_compact_1t", "#f59e0b"),
    ]
    by_p = {r["profile"]: r for r in entries}

    w, h = 880, 400
    lines = svg_header(
        w, h,
        "Fig 4. End-to-End SmolLM2-135M (30 Layers) Decode Speed & Held-Out Perplexity",
        "Measured on Intel Core i7-7820HQ (4C/8T AVX2). Superopt Exact achieves +17.3% 1T decode speedup at 0% size & 0% quality loss.",
    )
    x0, y0, pw, ph = 60, 88, 430, 230
    lines.append(f'  <text x="{x0}" y="76" fill="#e2e8f0" font-size="12" font-weight="600">Decode Throughput (tok/s, Higher = Faster)</text>')
    lines.append(f'  <line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#475569"/>')

    step = pw / len(groups)
    for i, (label, p_mt, p_1t, col) in enumerate(groups):
        gx = x0 + i * step + 14
        mt_v = by_p[p_mt]["decode_tok_s"]
        t1_v = by_p[p_1t]["decode_tok_s"] if p_1t and p_1t in by_p else 0.0
        h1 = (t1_v / 120.0) * ph
        hm = (mt_v / 120.0) * ph
        if t1_v > 0:
            lines.append(f'  <rect x="{gx:.1f}" y="{y0+ph-h1:.1f}" width="24" height="{h1:.1f}" rx="2" fill="{col}" opacity="0.7"/>')
            lines.append(f'  <text x="{gx+12:.1f}" y="{y0+ph-h1-4:.1f}" fill="#cbd5e1" font-size="10" text-anchor="middle">{t1_v:.0f}</text>')
        lines.append(f'  <rect x="{gx+28:.1f}" y="{y0+ph-hm:.1f}" width="24" height="{hm:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{gx+40:.1f}" y="{y0+ph-hm-4:.1f}" fill="#f8fafc" font-size="10" text-anchor="middle">{mt_v:.0f}</text>')
        lines.append(f'  <text x="{gx+26:.1f}" y="{y0+ph+16}" fill="#cbd5e1" font-size="10" text-anchor="middle">{label}</text>')
    lines.append(f'  <text x="{x0}" y="356" fill="#94a3b8" font-size="11">Left bar = 1 Thread | Right bar = 8 Threads (tok/s)</text>')

    # Right: Held-out Perplexity & Package Size table-bars
    rx0 = 540
    lines.append(f'  <text x="{rx0}" y="76" fill="#e2e8f0" font-size="12" font-weight="600">Held-Out Perplexity (Lower = Better) &amp; Size</text>')
    for i, (label, p_mt, _, col) in enumerate(groups):
        r = by_p[p_mt]
        y = 104 + i * 48
        ppl = r["heldout_ppl"]
        pkg_mb = r.get("disk_bytes", r["package_bytes"]) / 1048576.0
        bw = min(ppl / 40.0 * 220.0, 220.0)
        lines.append(f'  <text x="{rx0}" y="{y}" fill="#e2e8f0" font-size="11" font-weight="600">{label} ({pkg_mb:.1f} MiB)</text>')
        bar_col = "#f43f5e" if ppl > 25.0 else col
        lines.append(f'  <rect x="{rx0}" y="{y+6}" width="{bw:.1f}" height="16" rx="3" fill="{bar_col}"/>')
        lines.append(f'  <text x="{rx0+bw+8:.1f}" y="{y+18}" fill="#f8fafc" font-size="11">PPL {ppl:.2f}</text>')

    lines.append("</svg>")
    (RES / "fig4_full_model_smollm2.svg").write_text("\n".join(lines))


if __name__ == "__main__":
    export_csvs()
    plot_fig1_weight_structure()
    plot_fig2_exp_a_icache()
    plot_fig3_backends_pareto()
    plot_fig4_full_model()
    print("Generated 4 SVG charts in", RES)
