#!/usr/bin/env python3
"""Track A: Automated, reproducible competitive benchmark suite against optimized upstream llama.cpp.
Quantizes F16 GGUF checkpoints into Q8_0, Q4_0, Q4_K_S, Q4_K_M, Q3_K_S, Q3_K_M, IQ4_NL, IQ3_XXS
plus benchmarks our bit-identical q4mse.gguf across 1/2/4/8 threads, prefill, decode, startup, RSS,
and exact held-out perplexity on the same 4 held-out passages."""

import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "artifacts" / "gguf"
LLAMA_BIN = ROOT / "artifacts" / "third_party" / "llama.cpp" / "build" / "bin"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

HELDOUT_TEXT = """Photosynthesis is the biochemical process by which plants, algae, and cyanobacteria convert light energy into chemical energy stored in carbohydrate molecules. Inside chloroplasts, chlorophyll pigments absorb photons predominantly in the blue and red regions of the visible spectrum, exciting electrons that travel through photosystems II and I along the thylakoid membrane. This electron transport chain establishes a proton gradient that drives ATP synthase while reducing NADP+ to NADPH, providing the energy and reducing power needed for the Calvin cycle to fix atmospheric carbon dioxide into glucose.

Binary search locates a target value within a sorted array by repeatedly dividing the remaining search interval in half. At each step, the algorithm compares the target with the middle element; if they are unequal, the half in which the target cannot lie is eliminated and the search continues on the remaining half until the element is found or the interval becomes empty. Because each comparison halves the number of candidate positions, binary search runs in logarithmic time O(log n) in the worst case and requires only constant auxiliary memory when implemented iteratively.

In probability theory, Bayes theorem relates the conditional probability of a hypothesis given observed evidence to the prior probability of the hypothesis and the likelihood of observing that evidence under the hypothesis. Formally, P(H|E) equals P(E|H) multiplied by P(H) divided by the marginal probability P(E). This relationship underpins statistical inference, medical diagnostic testing, spam filtering, and sequential belief updating whenever noisy measurements must be combined with prior domain knowledge.

The invention of the movable-type printing press in mid-fifteenth-century Europe dramatically lowered the marginal cost of reproducing books and pamphlets. Prior to mechanical printing, manuscripts were copied by hand in scriptoria, restricting literacy and scholarly exchange to small religious and aristocratic elites. Within decades of Gutenberg's workshop in Mainz, hundreds of printing houses operated across the continent, accelerating the spread of vernacular literature, scientific treatises, standardized maps, and Reformation-era debates."""

HELDOUT_FILE = ROOT / "artifacts" / "heldout_eval.txt"
HELDOUT_FILE.write_text(HELDOUT_TEXT)


def run_cmd(cmd, capture=True):
    return subprocess.run(cmd, capture_output=capture, text=True)


def quantize_if_needed(f16_path: Path, out_path: Path, qtype: str) -> bool:
    if out_path.exists():
        return True
    r = run_cmd([str(LLAMA_BIN / "llama-quantize"), str(f16_path), str(out_path), qtype])
    if r.returncode != 0:
        print(f"  [WARN] llama-quantize {qtype} failed: {r.stderr.strip()[:200]}")
        return False
    return True


def bench_gguf(gguf_path: Path, model_tag: str, qtype: str, threads_list, runs=3, measure_ppl=True):
    size_bytes = gguf_path.stat().st_size
    size_mib = size_bytes / 1048576.0

    # 1. llama-bench JSON across thread counts (p=64, n=64 for clean decode + prefill!)
    t_str = ",".join(str(t) for t in threads_list)
    cmd = [
        str(LLAMA_BIN / "llama-bench"),
        "-m", str(gguf_path),
        "-t", t_str,
        "-p", "64",
        "-n", "64",
        "-r", str(runs),
        "-o", "json",
    ]
    r = run_cmd(cmd)
    bench_rows = []
    if r.returncode == 0 and r.stdout.strip():
        try:
            bench_rows = json.loads(r.stdout)
        except Exception as e:
            print(f"  [WARN] llama-bench json parse error: {e}")

    # Organize by threads
    by_t = {}
    for row in bench_rows:
        t = row.get("n_threads")
        by_t.setdefault(t, {})
        if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            by_t[t]["prefill_tps"] = row.get("avg_ts", 0.0)
            by_t[t]["prefill_std"] = row.get("stddev_ts", 0.0)
        elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            by_t[t]["decode_tps"] = row.get("avg_ts", 0.0)
            by_t[t]["decode_std"] = row.get("stddev_ts", 0.0)

    # 2. Measure peak RSS & warm startup via /usr/bin/time -v on llama-cli -n 8 -t 4
    t0 = time.perf_counter()
    rc = run_cmd([
        "/usr/bin/time", "-v",
        str(LLAMA_BIN / "llama-cli"),
        "-m", str(gguf_path),
        "-p", "Hello",
        "-n", "8",
        "--temp", "0",
        "-t", "4",
        "--single-turn",
    ])
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_rss_mib = 0.0
    m = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", rc.stderr)
    if m:
        peak_rss_mib = int(m.group(1)) / 1024.0

    # 3. Held-out perplexity on exact 4-passage heldout_eval.txt (-c 512 --chunks 1)
    ppl = None
    if measure_ppl:
        rp = run_cmd([
            str(LLAMA_BIN / "llama-perplexity"),
            "-m", str(gguf_path),
            "-f", str(HELDOUT_FILE),
            "-t", "4",
            "-c", "512",
        ])
        out_all = rp.stdout + "\n" + rp.stderr
        pm = re.search(r"Final estimate: PPL = ([0-9.]+)", out_all)
        if not pm:
            pm = re.search(r"\[1\]([0-9.]+)", out_all)
        if pm:
            ppl = float(pm.group(1))

    res = {
        "engine": "llama.cpp",
        "llama_commit": "ed2153e",
        "model": model_tag,
        "quant": qtype,
        "file_bytes": size_bytes,
        "file_mib": round(size_mib, 2),
        "by_threads": by_t,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "cli_8tok_wall_ms": round(wall_ms, 1),
        "heldout_ppl_llamacpp": ppl,
    }
    d4 = by_t.get(4, {}).get("decode_tps", 0.0)
    d1 = by_t.get(1, {}).get("decode_tps", 0.0)
    p4 = by_t.get(4, {}).get("prefill_tps", 0.0)
    print(f"  {model_tag:<14} {qtype:<10} {size_mib:>7.2f}M | 1T={d1:>6.1f} | 4T={d4:>6.1f} t/s | PP64(4T)={p4:>6.1f} | RSS={peak_rss_mib:>6.1f}M | PPL={ppl}")
    return res


def main():
    all_rows = []
    models = [
        ("smollm2-135m", [1, 2, 4, 8], ["Q8_0", "Q4_0", "Q4_K_S", "Q4_K_M", "Q3_K_S", "Q3_K_M", "IQ4_NL", "IQ3_XXS"]),
        ("smollm2-360m", [1, 2, 4, 8], ["Q8_0", "Q4_0", "Q4_K_M", "Q3_K_M", "IQ4_NL", "IQ3_XXS"]),
        ("qwen25-1.5b",  [1, 2, 4, 8], ["Q8_0", "Q4_0", "Q4_K_S", "Q4_K_M", "Q3_K_S", "Q3_K_M", "IQ4_NL", "IQ3_XXS"]),
    ]

    print("=== Track A: Independent Competitive Benchmarks (Optimized Native llama.cpp) ===")
    for tag, tlist, qtypes in models:
        f16_path = GGUF / f"{tag}-f16.gguf"
        q4mse_path = GGUF / f"{tag}-q4mse.gguf"
        print(f"\n--- {tag} ---")
        # Benchmark F16 (on 135m & 360m, skip 1.5b F16 slow 1T)
        if tag != "qwen25-1.5b":
            all_rows.append(bench_gguf(f16_path, tag, "F16", [1, 4], runs=3, measure_ppl=True))
        else:
            all_rows.append(bench_gguf(f16_path, tag, "F16", [4], runs=2, measure_ppl=False))

        # Benchmark bit-identical Q4_0_MSE!
        if q4mse_path.exists():
            all_rows.append(bench_gguf(q4mse_path, tag, "Q4_0_MSE_IDENTICAL", tlist, runs=3, measure_ppl=True))

        # Quantize and benchmark standard llama.cpp formats
        for qt in qtypes:
            out_p = GGUF / f"{tag}-{qt.lower()}.gguf"
            if quantize_if_needed(f16_path, out_p, qt):
                all_rows.append(bench_gguf(out_p, tag, qt, tlist, runs=3, measure_ppl=True))

    out_json = RES / "p3_llamacpp_bench.json"
    out_json.write_text(json.dumps(all_rows, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
