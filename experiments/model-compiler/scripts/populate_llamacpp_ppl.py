#!/usr/bin/env python3
"""Populate held-out perplexity (-c 128, 3 chunks on artifacts/heldout_eval.txt)
for all llama.cpp GGUF checkpoints in results/p3_llamacpp_bench.json and p3_llamacpp_qwen7b.json."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "artifacts" / "gguf"
LLAMA_PPL = ROOT / "artifacts" / "third_party" / "llama.cpp" / "build" / "bin" / "llama-perplexity"
HELDOUT = ROOT / "artifacts" / "heldout_eval.txt"
RES = ROOT / "results"


def eval_ppl(gguf_path: Path, ctx: int = 128) -> float | None:
    if not gguf_path.exists():
        return None
    r = subprocess.run(
        [str(LLAMA_PPL), "-m", str(gguf_path), "-f", str(HELDOUT), "-t", "4", "-c", str(ctx)],
        capture_output=True,
        text=True,
    )
    out = r.stdout + "\n" + r.stderr
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", out)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\[3\]([0-9.]+)", out) or re.search(r"\[2\]([0-9.]+)", out) or re.search(r"\[1\]([0-9.]+)", out)
    return float(m2.group(1)) if m2 else None


def gguf_for_row(row: dict) -> Path:
    tag = row["model"]
    q = row["quant"]
    if q == "Q4_0_MSE_IDENTICAL":
        return GGUF / f"{tag}-q4mse.gguf"
    return GGUF / f"{tag}-{q.lower()}.gguf"


def process_file(path: Path):
    if not path.exists():
        return
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else [data]
    for row in rows:
        gp = gguf_for_row(row)
        if row.get("heldout_ppl_llamacpp") is not None:
            print(f"  [skip] {row['model']:<14} {row['quant']:<18} PPL={row['heldout_ppl_llamacpp']:.3f}")
            continue
        # Skip huge F16 1.5B if not needed? Actually 1.5B F16 c=128 only takes ~5s!
        ppl = eval_ppl(gp, ctx=128)
        row["heldout_ppl_llamacpp"] = ppl
        row["heldout_ppl_ctx"] = 128
        print(f"  [eval] {row['model']:<14} {row['quant']:<18} PPL={ppl}")
    path.write_text(json.dumps(rows if isinstance(data, list) else rows[0], indent=2))
    print(f"Updated {path}")


if __name__ == "__main__":
    process_file(RES / "p3_llamacpp_bench.json")
    process_file(RES / "p3_llamacpp_qwen7b.json")
