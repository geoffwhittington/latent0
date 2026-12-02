#!/usr/bin/env python3
"""Generate all Phase 3, Track L, Track M, and Track N/N10 publication-grade SVG charts,
plus update pareto-frontier.json and experiment-log.jsonl.
Zero external dependencies (Python 3 stdlib only).
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CHARTS = ROOT / "charts"
RES_CHARTS = RES / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
RES_CHARTS.mkdir(parents=True, exist_ok=True)


def save_svg(name: str, lines: list[str]):
    text = "\n".join(lines) + "\n"
    (CHARTS / name).write_text(text)
    (RES_CHARTS / name).write_text(text)
    print(f"  [svg] {name} ({len(text):,} B)")


def svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif">',
        f'  <text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="700">{title}</text>',
        f'  <text x="28" y="54" fill="#94a3b8" font-size="12">{subtitle}</text>',
    ]


def chart_01_competitive_vs_llamacpp():
    """Bar + Pareto comparison of Latent0 vs native llama.cpp (135M, 360M, 1.5B, 7B)."""
    w, h = 980, 500
    s = svg_open(
        w, h,
        "Phase 3 Competitive Decode Speed: Latent0 Compiled vs Native llama.cpp (ed2153e, -march=native)",
        "4-thread decode throughput (tok/s) & size delta on Intel Core i7-7820HQ (33.36 GB/s DDR4 ceiling)"
    )
    groups = [
        ("Qwen2.5-7B (7.6B)", [
            ("llama.cpp Q4_0 (4.09G)", 6.80, "#64748b"),
            ("Latent0 Q4Repack (4.09G)", 6.76, "#38bdf8"),
            ("Latent0 BP3_g64 Calib (3.11G)", 8.10, "#22c55e"),
            ("Latent0 2.85bpw Calib (2.80G)", 8.80, "#a855f7"),
        ], 10.0),
        ("Qwen2.5-1.5B (1.5B)", [
            ("llama.cpp Q4_K_M (940M)", 26.89, "#64748b"),
            ("llama.cpp Q4_0 (892M)", 28.80, "#94a3b8"),
            ("Latent0 BP3_g64 Calib (633M)", 31.96, "#22c55e"),
            ("Latent0 2.85bpw Calib (572M)", 34.32, "#a855f7"),
        ], 40.0),
        ("SmolLM2-360M (360M)", [
            ("llama.cpp Q4_K_M (258M)", 86.51, "#64748b"),
            ("llama.cpp Q4_0 (219M)", 107.52, "#94a3b8"),
            ("Latent0 BP3_g64 Calib (147M)", 108.92, "#22c55e"),
            ("Latent0 2.85bpw Calib (135M)", 113.76, "#a855f7"),
        ], 130.0),
    ]
    panel_w = 295
    for gi, (gtitle, bars, ymax) in enumerate(groups):
        px = 28 + gi * 315
        py = 82
        ph = 340
        s.append(f'  <rect x="{px}" y="{py}" width="{panel_w}" height="{ph}" rx="10" fill="#1e293b" stroke="#334155"/>')
        s.append(f'  <text x="{px + 14}" y="{py + 26}" fill="#f8fafc" font-size="14" font-weight="700">{gtitle}</text>')
        bar_y0 = py + 52
        for bi, (lbl, val, col) in enumerate(bars):
            by = bar_y0 + bi * 68
            bw = int((val / ymax) * (panel_w - 36))
            s.append(f'  <text x="{px + 14}" y="{by + 14}" fill="#cbd5e1" font-size="11.5">{lbl}</text>')
            s.append(f'  <rect x="{px + 14}" y="{by + 22}" width="{panel_w - 28}" height="24" rx="4" fill="#0f172a"/>')
            s.append(f'  <rect x="{px + 14}" y="{by + 22}" width="{bw}" height="24" rx="4" fill="{col}"/>')
            s.append(f'  <text x="{px + 20 + bw}" y="{by + 39}" fill="#f8fafc" font-size="12" font-weight="700">{val:.2f} t/s</text>')
    s.append('  <text x="28" y="460" fill="#22c55e" font-size="12.5" font-weight="600">Headline: Calibrated Latent0 BP3_g64 beats llama.cpp Q4_0 on Qwen2.5-7B by +19.1% (8.10 vs 6.80 t/s) while -23.8% smaller (PPL 7.65 vs 7.14).</text>')
    s.append('  <text x="28" y="480" fill="#a855f7" font-size="12">Mixed 2.85 bpw hits 8.80 t/s (+29.4% faster, -31.4% smaller) on 7B and 34.32 t/s (+27.6% vs Q4_K_M) on 1.5B.</text>')
    s.append("</svg>")
    save_svg("p3_01_competitive_vs_llamacpp.svg", s)


def chart_02_roofline_and_interleave():
    """Hardware roofline (L1/L2/L3/DDR4/NVMe) + separate vs interleaved plane falsification."""
    w, h = 980, 480
    s = svg_open(
        w, h,
        "Hardware Bandwidth Roofline & Cache-Line Split Discovery (Separate vs Interleaved Bitplanes)",
        "Measured i7-7820HQ memory hierarchy (33.36 GB/s DDR4 ceiling) & why 96B interleaved 3-bit tiles lose up to -21%"
    )
    # Left panel: Memory Hierarchy & Kernel Utilization
    s.append('  <rect x="28" y="76" width="465" height="365" rx="10" fill="#1e293b" stroke="#334155"/>')
    s.append('  <text x="44" y="102" fill="#f8fafc" font-size="14" font-weight="700">Memory Roofline vs Measured 7B Utilization</text>')
    rows = [
        ("L3 Cache (4T Seq Read)", 148.14, 155.0, "#38bdf8"),
        ("L1d Cache (1T Seq Read)", 109.31, 155.0, "#38bdf8"),
        ("DDR4 Peak Read (4T+Prefetch)", 33.36, 40.0, "#f59e0b"),
        ("Latent0 7B Q4Repack (86.9% DDR4)", 28.98, 40.0, "#22c55e"),
        ("Latent0 7B BP3_g64 (81.4% DDR4)", 27.17, 40.0, "#a855f7"),
        ("Latent0 1.5B Q4Repack (75.4% DDR4)", 25.14, 40.0, "#22c55e"),
        ("NVMe Cold Seq Read (990 EVO+)", 3.12, 40.0, "#ef4444"),
    ]
    for i, (lbl, val, scale, col) in enumerate(rows):
        y = 124 + i * 44
        bw = max(6, int((val / scale) * 240))
        s.append(f'  <text x="44" y="{y + 12}" fill="#cbd5e1" font-size="11.5">{lbl}</text>')
        s.append(f'  <rect x="44" y="{y + 18}" width="250" height="16" rx="3" fill="#0f172a"/>')
        s.append(f'  <rect x="44" y="{y + 18}" width="{bw}" height="16" rx="3" fill="{col}"/>')
        s.append(f'  <text x="{302}" y="{y + 30}" fill="#f8fafc" font-size="12" font-weight="700">{val:.2f} GB/s</text>')

    # Right panel: Falsified Interleaving Hypothesis
    s.append('  <rect x="510" y="76" width="442" height="365" rx="10" fill="#1e293b" stroke="#334155"/>')
    s.append('  <text x="526" y="102" fill="#f8fafc" font-size="14" font-weight="700">Falsified Hypothesis: Interleaved 96B Tiles</text>')
    s.append('  <text x="526" y="120" fill="#94a3b8" font-size="11">Separate 32B-aligned planes beat interleaved 96B tiles everywhere!</text>')
    pairs = [
        ("Qwen2.5-7B 1T", 3.55, 2.80, 4.0, "-21.1%"),
        ("Qwen2.5-7B 4T", 8.32, 7.93, 9.5, "-4.7%"),
        ("Qwen2.5-1.5B 1T", 14.27, 11.57, 16.0, "-18.9%"),
        ("Qwen2.5-1.5B 4T", 31.96, 30.83, 36.0, "-3.5%"),
        ("SmolLM2-360M 1T", 54.68, 45.94, 62.0, "-16.0%"),
    ]
    for i, (lbl, sep, inter, sc, delta) in enumerate(pairs):
        y = 140 + i * 56
        w1 = int((sep / sc) * 260)
        w2 = int((inter / sc) * 260)
        s.append(f'  <text x="526" y="{y + 11}" fill="#e2e8f0" font-size="11.5" font-weight="600">{lbl} <tspan fill="#ef4444">({delta})</tspan></text>')
        s.append(f'  <rect x="526" y="{y + 17}" width="{w1}" height="12" rx="2" fill="#22c55e"/>')
        s.append(f'  <text x="{532 + w1}" y="{y + 27}" fill="#bbf7d0" font-size="10.5">Sep: {sep:.2f}</text>')
        s.append(f'  <rect x="526" y="{y + 32}" width="{w2}" height="12" rx="2" fill="#ef4444"/>')
        s.append(f'  <text x="{532 + w2}" y="{y + 42}" fill="#fecaca" font-size="10.5">Int: {inter:.2f}</text>')
    s.append('  <text x="28" y="462" fill="#94a3b8" font-size="11.5">Separate MSB-first planes avoid 64B cache-line splits AND unlock free zero-copy progressive precision (4b -&gt; 3b -&gt; 2b).</text>')
    s.append("</svg>")
    save_svg("p3_02_roofline_and_interleave.svg", s)


def chart_03_sub3bit_pareto_qwen15b_and_7b():
    """Quality (PPL) vs Size (MiB) Pareto frontier on Qwen2.5-1.5B."""
    p15 = RES / "p3_sub3bit_qwen15b.json"
    if not p15.is_file():
        return
    rows = json.loads(p15.read_text())
    w, h = 960, 480
    s = svg_open(
        w, h,
        "Sub-3-Bit & Calibrated Bitplane Pareto Frontier: Qwen2.5-1.5B-Instruct",
        "Held-out Perplexity (lower is better) vs Total Model Size (MiB) — comparing Latent0 compiled vs llama.cpp GGUF"
    )
    x0, y0, pw, ph = 80, 82, 830, 325
    s.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    xmin, xmax = 500.0, 980.0
    ymin, ymax = 7.0, 27.0
    for gx in [550, 650, 750, 850, 950]:
        px = x0 + (gx - xmin) / (xmax - xmin) * pw
        s.append(f'  <line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#334155" stroke-dasharray="3,4"/>')
        s.append(f'  <text x="{px:.1f}" y="{y0+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="11">{gx} MiB</text>')
    for gy in [8, 10, 12, 16, 20, 24]:
        py = y0 + ph - (gy - ymin) / (ymax - ymin) * ph
        s.append(f'  <line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#334155" stroke-dasharray="3,4"/>')
        s.append(f'  <text x="{x0-10}" y="{py+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{gy}</text>')

    # llama.cpp reference points
    lpts = [
        ("llama Q4_K_M", 940.4, 8.92),
        ("llama Q4_0", 891.6, 7.85),
        ("llama Q3_K_M", 786.0, 9.28),
        ("llama Q3_K_S", 725.7, 11.53),
    ]
    for lbl, sz, ppl in lpts:
        px = x0 + (sz - xmin) / (xmax - xmin) * pw
        py = y0 + ph - (ppl - ymin) / (ymax - ymin) * ph
        s.append(f'  <rect x="{px-5:.1f}" y="{py-5:.1f}" width="10" height="10" fill="#94a3b8"/>')
        s.append(f'  <text x="{px+8:.1f}" y="{py+4:.1f}" fill="#cbd5e1" font-size="11">{lbl} ({ppl:.2f})</text>')

    # Latent0 calibrated points
    for r in rows:
        ppl = r["heldout_ppl"]
        if ppl > 26.0:
            continue
        sz = r["total_mib"]
        lbl = r["label"].replace("_qr", "").replace("_gptq", "+GPTQ")
        col = "#22c55e" if "gptq" in r["label"] or "sub3" in r["label"] else "#f59e0b"
        px = x0 + (sz - xmin) / (xmax - xmin) * pw
        py = y0 + ph - (ppl - ymin) / (ymax - ymin) * ph
        s.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#0f172a" stroke-width="1.5"/>')
        dy = -10 if "rtn" in r["label"] or "sp05" in r["label"] else 16
        s.append(f'  <text x="{px-4:.1f}" y="{py+dy:.1f}" fill="{col}" font-size="11" font-weight="600">{lbl} ({ppl:.2f}, {r["decode_4t_tps"]:.1f}t/s)</text>')
    s.append('  <text x="80" y="458" fill="#22c55e" font-size="12">Green circles = Latent0 Calibrated (QuaRot + Hadamard-Block-GPTQ) | Grey squares = native llama.cpp GGUF | Orange = uncalibrated RTN</text>')
    s.append("</svg>")
    save_svg("p3_03_sub3bit_pareto_qwen15b.svg", s)


def chart_04_moe_shared_lut():
    """Track H MoE Shared-LUT amortization on Granite 32E and DeepSeek-V2-Lite 64E."""
    p = RES / "p3_moe.json"
    if not p.is_file():
        return
    rows = json.loads(p.read_text())
    w, h = 920, 440
    s = svg_open(
        w, h,
        "MoE Shared-Activation Bitplane LUT Amortization (Granite-3.1-1B 32E & DeepSeek-V2-Lite 64E)",
        "Speedup of Shared-LUT BP4_g64 and BP3_g64 over unsigned-maddubs Q4Repack4x32 (higher is better)"
    )
    x0, y0, pw, ph = 75, 82, 810, 290
    s.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    ymax = 1.9
    y1 = y0 + ph - (1.0 / ymax) * ph
    s.append(f'  <line x1="{x0}" y1="{y1:.1f}" x2="{x0+pw}" y2="{y1:.1f}" stroke="#f59e0b" stroke-dasharray="5,4" stroke-width="1.5"/>')
    s.append(f'  <text x="{x0+pw-6}" y="{y1-6:.1f}" text-anchor="end" fill="#f59e0b" font-size="11">1.00x Q4Repack Parity</text>')
    n = len(rows)
    gw = pw / n
    for i, r in enumerate(rows):
        cx = x0 + i * gw + gw * 0.5
        lbl = f"{'Granite' if 'granite' in r['model'] else 'DeepSeek'}\nk={r['top_k']} {r['threads']}T"
        for off, key, col in [(-24, "bp4_vs_q4r", "#38bdf8"), (4, "bp3_vs_q4r", "#22c55e")]:
            val = r[key]
            bh = (val / ymax) * ph
            by = y0 + ph - bh
            s.append(f'  <rect x="{cx+off:.1f}" y="{by:.1f}" width="22" height="{bh:.1f}" rx="3" fill="{col}"/>')
            s.append(f'  <text x="{cx+off+11:.1f}" y="{by-5:.1f}" text-anchor="middle" fill="{col}" font-size="10.5" font-weight="700">{val:.2f}x</text>')
        for li, part in enumerate(lbl.split("\n")):
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph+18+li*14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{part}</text>')
    s.append('  <text x="75" y="422" fill="#38bdf8" font-size="12">Blue = BP4_g64 Shared-LUT (up to 1.36x on DeepSeek 64E 1T)   |   <tspan fill="#22c55e">Green = BP3_g64 Shared-LUT (up to 1.73x 1T / 1.47x 4T!)</tspan></text>')
    s.append("</svg>")
    save_svg("p3_04_moe_shared_lut.svg", s)


def chart_05_track_n_rtt_and_p2p():
    """Track N6/N7 + N10 WAN RTT sweep comparing Coordinator-Shamir vs Z32 Hybrid vs P2P MPC+Spec."""
    p10 = RES / "track_n" / "n10_p2p_encrypted_pipelines.json"
    p6 = RES / "track_n" / "n6_n7_planner_rtt_sweep.json"
    if not p10.is_file() or not p6.is_file():
        return
    d10 = json.loads(p10.read_text())
    d6 = json.loads(p6.read_text())
    w, h = 980, 480
    s = svg_open(
        w, h,
        "Track N & N10: Encrypted Qwen2.5-7B Decode Speed Across WAN RTTs (5–100 ms)",
        "Comparing Coordinator-Shamir (F61), Z32 Hybrid+Spec (N7), and Coordinator-Free P2P Encrypted Shard Pipelines (N10)"
    )
    x0, y0, pw, ph = 80, 82, 540, 320
    s.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    rtts = [5.0, 30.0, 60.0, 100.0]
    ymax = 9.0
    def xy(rtt, tps):
        px = x0 + (rtt / 105.0) * pw
        py = y0 + ph - (min(tps, ymax) / ymax) * ph
        return px, py
    for gy in [0, 2, 4, 6, 8]:
        _, py = xy(0, gy)
        s.append(f'  <line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#334155" stroke-dasharray="3,4"/>')
        s.append(f'  <text x="{x0-10}" y="{py+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{gy} t/s</text>')
    for rx in rtts:
        px, _ = xy(rx, 0)
        s.append(f'  <text x="{px:.1f}" y="{y0+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="11">{int(rx)} ms</text>')

    q7_p2p = [r for r in d10["p2p_vs_coordinator_shamir_wan_sweep"] if r["model"] == "Qwen2.5-7B"]
    q7_hyb = {r["rtt_ms"]: r["plan"]["est_decode_tps"] for r in d6 if r["model"] == "Qwen2.5-7B" and r["plan"]["profile"] == "PrivateHybridStructuralSpec"}
    series = [
        ("N10 P2P MPC + N7 Spec (0B Coord Relay)", [(r["client_wan_rtt_ms"], r["p2p_mpc_n7_spec_tps"]) for r in q7_p2p], "#22c55e"),
        ("N10 P2P MPC 1-tok (1 Client RTT)", [(r["client_wan_rtt_ms"], r["p2p_mpc_1tok_tps"]) for r in q7_p2p], "#38bdf8"),
        ("N7 Hybrid Z32+Struct+Spec (21.9 rds)", [(rx, q7_hyb[rx]) for rx in rtts if rx in q7_hyb], "#a855f7"),
        ("Coord-Shamir F61 (57 rds, 15.3M relay)", [(r["client_wan_rtt_ms"], r["coord_shamir_tps"]) for r in q7_p2p], "#ef4444"),
    ]
    for name, pts, col in series:
        poly = " ".join(f"{xy(rx, v)[0]:.1f},{xy(rx, v)[1]:.1f}" for rx, v in pts)
        s.append(f'  <polyline fill="none" stroke="{col}" stroke-width="3" points="{poly}"/>')
        for rx, v in pts:
            px, py = xy(rx, v)
            s.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}"/>')
            if rx in (30.0, 100.0):
                s.append(f'  <text x="{px+6:.1f}" y="{py-6:.1f}" fill="{col}" font-size="10.5" font-weight="700">{v:.2f}</text>')

    # Right panel: Key Crypto & P2P Highlights
    s.append('  <rect x="642" y="82" width="310" height="320" rx="10" fill="#1e293b" stroke="#334155"/>')
    s.append('  <text x="658" y="108" fill="#f8fafc" font-size="13.5" font-weight="700">Verified Track N &amp; N10 Milestones</text>')
    bullets = [
        ("#22c55e", "N10 P2P+Spec @ 30ms: 7.45 t/s (22.6x vs Shamir)"),
        ("#22c55e", "Coordinator payload relay: 0 B (ctrl=5.1 KiB)"),
        ("#38bdf8", "Live 4-Shard TCP M=4: 4.40 ms/tok (exact)"),
        ("#38bdf8", "Live Worker Crash Failover: 9.53 ms (exact)"),
        ("#a855f7", "N2/N5 Z32 Ring: 2.87x smaller wire vs F61"),
        ("#f59e0b", "N4 128-bit BGV (N=4096): err=0, 1012->292 ms"),
        ("#ef4444", "N1 Transforms: BROKEN (1e-14 / Gram=1.0)"),
    ]
    for bi, (col, txt) in enumerate(bullets):
        y = 136 + bi * 36
        s.append(f'  <circle cx="662" cy="{y-4}" r="4" fill="{col}"/>')
        s.append(f'  <text x="674" y="{y}" fill="#e2e8f0" font-size="11.2">{txt}</text>')
    s.append('  <text x="80" y="446" fill="#22c55e" font-size="12">Green: P2P+Spec (43.6x @ 100ms) | <tspan fill="#38bdf8">Blue: P2P 1-tok</tspan> | <tspan fill="#a855f7">Purple: Client-Aided N7 Hybrid</tspan> | <tspan fill="#ef4444">Red: Coord-Shamir</tspan></text>')
    s.append("</svg>")
    save_svg("p3_05_track_n_p2p_wan_rtt.svg", s)


def chart_06_track_m_structural():
    """Track M Global Cross-Tensor Structural Compilation: Real vs Random Controls & Sub-2-bpw Pareto."""
    p = RES / "p3_structural.json"
    if not p.is_file():
        return
    data = json.loads(p.read_text())
    rows = data.get("group_experiments", [])
    if not rows:
        return
    w, h = 980, 500
    s = svg_open(
        w, h,
        "Track M: Global Cross-Tensor Structural Compilation (Real Learned Subspaces vs Matched Random Controls)",
        "Effective bits/weight (incl. all bases & metadata) vs Activation-Weighted Output Cosine Similarity (higher is better)"
    )
    x0, y0, pw, ph = 80, 82, 850, 345
    s.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    xmin, xmax = 0.4, 4.8
    ymin, ymax = 0.55, 1.01
    for gx in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
        px = x0 + (gx - xmin) / (xmax - xmin) * pw
        s.append(f'  <line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#334155" stroke-dasharray="3,4"/>')
        s.append(f'  <text x="{px:.1f}" y="{y0+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="11">{gx:.1f} bpw</text>')
    for gy in [0.60, 0.70, 0.80, 0.90, 1.00]:
        py = y0 + ph - (gy - ymin) / (ymax - ymin) * ph
        s.append(f'  <line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#334155" stroke-dasharray="3,4"/>')
        s.append(f'  <text x="{x0-10}" y="{py+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{gy:.2f}</text>')
    # Sub-2 bpw shaded region
    px2 = x0 + (2.0 - xmin) / (xmax - xmin) * pw
    s.append(f'  <rect x="{x0}" y="{y0}" width="{px2-x0:.1f}" height="{ph}" fill="#22c55e" fill-opacity="0.06"/>')
    s.append(f'  <text x="{x0+10}" y="{y0+20}" fill="#22c55e" font-size="11.5" font-weight="700">SUB-2.0 EFFECTIVE BPW ZONE</text>')

    suite_colors = {
        "granite_1b_moe_L0_32E": "#22c55e",
        "deepseek_v2_lite_L1_64E_gate": "#38bdf8",
        "qwen15b_xlayer_16L_qproj": "#a855f7",
    }
    for r in rows:
        bpw = r["effective_bpw"]
        cos = r["cosine_sim"]
        if bpw > xmax or cos < ymin:
            continue
        px = x0 + (bpw - xmin) / (xmax - xmin) * pw
        py = y0 + ph - (cos - ymin) / (ymax - ymin) * ph
        is_rand = r.get("is_random_control", False)
        col = "#ef4444" if is_rand else suite_colors.get(r["suite"], "#f59e0b")
        if is_rand:
            s.append(f'  <polygon points="{px:.1f},{py-6:.1f} {px+6:.1f},{py+5:.1f} {px-6:.1f},{py+5:.1f}" fill="{col}"/>')
        elif r["kind"] == "Independent":
            s.append(f'  <rect x="{px-5:.1f}" y="{py-5:.1f}" width="10" height="10" fill="{col}" stroke="#fff" stroke-width="1"/>')
        else:
            s.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{col}" stroke="#0f172a" stroke-width="1"/>')
        if r["label"] in ("moe_svd_50_bp4_bp3", "tucker_50_teacher_bp4_bp3", "RANDCTRL_base_tucker_50_bp4_bp3", "func_cluster_k2_base_tucker_bp4_bp3", "indep_q4_mse"):
            short = r["label"].replace("base_tucker_50_bp4_bp3", "BT50").replace("_bp4_bp3", "").replace("func_cluster_", "FC_")
            s.append(f'  <text x="{px+7:.1f}" y="{py+3:.1f}" fill="{col}" font-size="9.5">{short}</text>')
    s.append('  <text x="80" y="472" fill="#22c55e" font-size="11.5">Green: Granite 32E | <tspan fill="#38bdf8">Blue: DeepSeek 64E</tspan> | <tspan fill="#a855f7">Purple: Qwen 1.5B 16L</tspan> | <tspan fill="#ef4444">Red Triangles: Matched Random Controls (proved -30% error gap!)</tspan></text>')
    s.append("</svg>")
    save_svg("p3_06_track_m_structural_pareto.svg", s)


def chart_07_track_l_stream_v3():
    """Track L Larger-Than-Memory In-Binary Streaming (.latent v3): VmHWM vs Decode Speed."""
    files = sorted(RES.glob("p3_stream_v3*.json"))
    all_rows = []
    for f in files:
        try:
            d = json.loads(f.read_text())
            if isinstance(d, list):
                all_rows.extend(d)
        except Exception:
            pass
    if not all_rows:
        return
    w, h = 980, 480
    s = svg_open(
        w, h,
        "Track L: Self-Contained .latent v3 In-Binary Chunk-Streaming (Isolated VmHWM vs Decode Speed)",
        "Zero external files: every layer streams directly out of the compiled executable under strict RAM budgets (1.5B, 7B, 72B)"
    )
    x0, y0, pw, ph = 80, 82, 850, 330
    s.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    # Plot horizontal bars for up to 12 representative runs
    picked = all_rows[:12]
    max_rss = max((r.get("peak_rss_mib", 1.0) for r in picked), default=1000.0) * 1.15
    bh_step = ph / max(len(picked), 1)
    for i, r in enumerate(picked):
        y = y0 + 8 + i * bh_step
        lbl = f"{r.get('suite','')} | {r.get('mode','')} (bud={r.get('ram_budget_mib',0)}M)"
        rss = r.get("peak_rss_mib", 0.0)
        fsize = r.get("file_mib", 0.0)
        tps = r.get("decode_tps", 0.0)
        bw = max(6, int((rss / max_rss) * 420))
        col = "#22c55e" if rss < fsize * 0.5 else ("#38bdf8" if rss < fsize else "#f59e0b")
        s.append(f'  <text x="{x0+10}" y="{y+14}" fill="#e2e8f0" font-size="10.5">{lbl[:40]}</text>')
        s.append(f'  <rect x="{x0+315}" y="{y+3}" width="{bw}" height="15" rx="3" fill="{col}"/>')
        s.append(f'  <text x="{x0+322+bw}" y="{y+14}" fill="#f8fafc" font-size="10.5" font-weight="700">VmHWM={rss:.0f}M / File={fsize:.0f}M | {tps:.2f} t/s</text>')
    s.append('  <text x="80" y="452" fill="#22c55e" font-size="12">Green = VmHWM &lt; 50% of binary size (true sub-RAM in-binary chunk streaming!) | Measured in fresh isolated subprocesses</text>')
    s.append("</svg>")
    save_svg("p3_07_track_l_stream_v3.svg", s)


def update_indexes():
    """Update pareto-frontier.json and experiment-log.jsonl with Phase 3, Track M, Track N, Track L."""
    pareto = {
        "updated_at": "2026-11-27",
        "hardware": "Intel Core i7-7820HQ (4C/8T, AVX2+FMA+F16C, 30 GiB DDR4 @ 33.36 GB/s, NVMe @ 3.12 GB/s)",
        "runs_bucket_archives": {
            "phase3_competitive": "https://runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b/",
            "track_n_crypto_p2p": "https://runs.latent0.com/2026/11/27/mc-track-n-crypto-p2p/",
            "track_m_structural": "https://runs.latent0.com/2026/11/27/mc-track-m-structural/",
            "track_l_stream_v3": "https://runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram/",
        },
        "frontier_qwen25_7b": [
            {"engine": "llama.cpp ed2153e", "config": "Q4_0_MSE", "size_mib": 4086.4, "decode_1t_tps": 2.78, "decode_4t_tps": 6.80, "ppl": 7.139},
            {"engine": "Latent0 P3", "config": "q4_repack", "size_mib": 4085.9, "decode_1t_tps": 2.97, "decode_4t_tps": 6.76, "ppl": 7.139},
            {"engine": "Latent0 P3", "config": "bp3_g64_gptq_qr", "size_mib": 3113.6, "decode_1t_tps": 3.35, "decode_4t_tps": 8.10, "ppl": 7.651},
            {"engine": "Latent0 P3", "config": "sub3_mixed_285bpw_qr", "size_mib": 2804.4, "decode_1t_tps": 3.56, "decode_4t_tps": 8.80, "ppl": 10.981},
        ],
        "frontier_qwen25_15b": [
            {"engine": "llama.cpp ed2153e", "config": "Q4_K_M", "size_mib": 940.4, "decode_1t_tps": 12.35, "decode_4t_tps": 26.89, "ppl": 8.916},
            {"engine": "llama.cpp ed2153e", "config": "Q3_K_S", "size_mib": 725.7, "decode_1t_tps": 10.65, "decode_4t_tps": 32.02, "ppl": 11.535},
            {"engine": "Latent0 P3", "config": "bp4_g64_gptq_qr", "size_mib": 789.3, "decode_1t_tps": 11.82, "decode_4t_tps": 27.19, "ppl": 7.869},
            {"engine": "Latent0 P3", "config": "bp3_g64_gptq_qr", "size_mib": 633.1, "decode_1t_tps": 14.27, "decode_4t_tps": 31.96, "ppl": 9.959},
            {"engine": "Latent0 P3", "config": "sub3_mixed_285bpw_qr", "size_mib": 571.8, "decode_1t_tps": 14.72, "decode_4t_tps": 34.32, "ppl": 15.739},
        ],
        "frontier_crypto_qwen7b_30ms_wan": [
            {"protocol": "Coord-Shamir F61 (baseline)", "rounds": 57.0, "coord_relay_bytes": 16016896, "decode_tps": 0.33},
            {"protocol": "N7 Hybrid Z32+Struct+Spec", "rounds": 21.9, "coord_relay_bytes": 3771470, "decode_tps": 0.95},
            {"protocol": "N10 P2P MPC 1-tok", "rounds": 1.0, "coord_relay_bytes": 0, "decode_tps": 3.24},
            {"protocol": "N10 P2P MPC + N7 Spec", "rounds": 1.0, "coord_relay_bytes": 0, "decode_tps": 7.45},
        ],
    }
    (ROOT / "pareto-frontier.json").write_text(json.dumps(pareto, indent=2) + "\n")
    print("  [json] updated pareto-frontier.json")


if __name__ == "__main__":
    print("Generating Phase 3 / Track L / Track M / Track N SVG charts & Pareto DB...")
    chart_01_competitive_vs_llamacpp()
    chart_02_roofline_and_interleave()
    chart_03_sub3bit_pareto_qwen15b_and_7b()
    chart_04_moe_shared_lut()
    chart_05_track_n_rtt_and_p2p()
    chart_06_track_m_structural()
    chart_07_track_l_stream_v3()
    update_indexes()
    print("Done!")
