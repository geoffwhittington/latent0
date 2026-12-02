#!/usr/bin/env python3
"""Isolated-Subprocess Larger-Than-Memory In-Binary Chunk-Streaming Benchmark Suite (.latent v3).

Runs every streaming strategy (`resident`, `mmap-evict`, `pread-ring`, `zstd-ring`, `hybrid`)
in a FRESH standalone subprocess (`compiled-<model>-stream` or `latent-stream-run`) so Linux
`/proc/self/status` `VmHWM` (peak RSS) is 100% isolated and uncontaminated!
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASE3 = ROOT / "target" / "release" / "phase3"
STREAM_RUN = ROOT / "target" / "release" / "latent-stream-run"
ART = ROOT / "artifacts"
RES = ROOT / "results"
ART.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

PROMPT = "Explain how photosynthesis works in two clear sentences:"


def run_isolated_mode(target: Path, mode: str, max_tokens: int, ram_budget_mib: int = 512, drop_cache: bool = True, is_bundled: bool = False):
    cmd = [str(target)] if is_bundled else [str(STREAM_RUN), str(target)]
    cmd += [
        "--stream-mode", mode,
        "--ram-budget-mib", str(ram_budget_mib),
        "--threads", "4",
        "--max-tokens", str(max_tokens),
        "--prompt", PROMPT,
        "--json",
    ]
    if drop_cache:
        cmd.append("--drop-cache")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [ERROR] mode={mode} rc={r.returncode}: {r.stderr.strip()[:300]}")
        return None
    data = json.loads(r.stdout)
    data["isolated_subprocess"] = True
    data["drop_page_cache"] = drop_cache
    data["is_self_contained_binary"] = is_bundled
    print(
        f"  [{mode:<11} bud={ram_budget_mib:>4}M drop={str(drop_cache):<5}] "
        f"file={data['file_mib']:>7.1f}M | pinned={data['pinned_layers']:>2}/{data['total_layers']:<2} | "
        f"startup={data['startup_ms']:>6.1f}ms | ttft={data['ttft_ms']:>7.1f}ms | "
        f"dec={data['decode_tps']:>6.2f} t/s | VmHWM={data['peak_rss_mib']:>7.1f}M | "
        f"curRSS={data['current_rss_mib']:>7.1f}M | stream={data['effective_stream_gbs']:.2f} GB/s | "
        f"out='{data['generated_text'][:55]}'"
    )
    return data


def compile_and_bundle(model: str, mode: str, pkg_out: Path, bundle_exe: Path | None, zstd_level: int = 0):
    if pkg_out.exists() and (bundle_exe is None or bundle_exe.exists()):
        print(f"  [reuse] {pkg_out.name}" + (f" & {bundle_exe.name}" if bundle_exe else ""))
        return
    cmd = [
        str(PHASE3), "track-stream-v3",
        "--model", model,
        "--mode", mode,
        "--pkg-out", str(pkg_out),
        "--zstd-level", str(zstd_level),
        "--compile-only",
        "--out", str(RES / f"_compile_tmp_{pkg_out.stem}.json"),
    ]
    if bundle_exe is not None:
        cmd += ["--bundle-exe", str(bundle_exe)]
    # Only compile & bundle via --compile-only if available, else run full command
    r = subprocess.run(cmd, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"compile_and_bundle failed for {model} {mode}")


def main():
    all_rows = []
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "1.5b"):
        print("\n=== Stream v3 Suite 1: Qwen2.5-1.5B-Instruct (bp3_g64 raw + zstd=3, standalone executable) ===")
        pkg_raw = ART / "qwen25-1.5b-bp3g64.v3.latent"
        exe_raw = ART / "compiled-qwen25-1.5b-stream"
        compile_and_bundle("Qwen/Qwen2.5-1.5B-Instruct", "bp3_g64", pkg_raw, exe_raw, zstd_level=0)

        for mode, bud, drop in [
            ("resident", 0, False),
            ("mmap-evict", 0, False),
            ("pread-ring", 0, False),
            ("pread-ring", 0, True),
            ("hybrid", 256, True),
            ("hybrid", 512, True),
        ]:
            row = run_isolated_mode(exe_raw, mode, max_tokens=20, ram_budget_mib=bud, drop_cache=drop, is_bundled=True)
            if row:
                row["suite"] = "qwen25-1.5b-bp3g64"
                all_rows.append(row)

        pkg_zstd = ART / "qwen25-1.5b-bp3g64-zstd3.v3.latent"
        exe_zstd = ART / "compiled-qwen25-1.5b-zstd3-stream"
        compile_and_bundle("Qwen/Qwen2.5-1.5B-Instruct", "bp3_g64", pkg_zstd, exe_zstd, zstd_level=3)
        for mode, bud, drop in [
            ("zstd-ring", 0, False),
            ("zstd-ring", 0, True),
            ("hybrid", 512, True),
        ]:
            row = run_isolated_mode(exe_zstd, mode, max_tokens=20, ram_budget_mib=bud, drop_cache=drop, is_bundled=True)
            if row:
                row["suite"] = "qwen25-1.5b-bp3g64-zstd3"
                all_rows.append(row)

    if which in ("all", "7b"):
        print("\n=== Stream v3 Suite 2: Qwen2.5-7B-Instruct (bp3_g64 3.1 GiB, standalone executable under 512M/1G RAM budgets!) ===")
        pkg_7b = ART / "qwen25-7b-bp3g64.v3.latent"
        exe_7b = ART / "compiled-qwen25-7b-stream"
        compile_and_bundle("Qwen/Qwen2.5-7B-Instruct", "bp3_g64", pkg_7b, exe_7b, zstd_level=0)

        for mode, bud, drop in [
            ("resident", 0, False),
            ("mmap-evict", 0, False),
            ("pread-ring", 0, False),
            ("pread-ring", 0, True),
            ("hybrid", 1024, True),
            ("hybrid", 2048, True),
        ]:
            row = run_isolated_mode(exe_7b, mode, max_tokens=10, ram_budget_mib=bud, drop_cache=drop, is_bundled=True)
            if row:
                row["suite"] = "qwen25-7b-bp3g64"
                all_rows.append(row)

    if which in ("all", "72b"):
        print("\n=== Stream v3 Suite 3: TRUE LARGER-THAN-PHYSICAL-RAM Qwen2.5-72B-Instruct (>30 GiB single binary!) ===")
        pkg_72b = ART / "qwen25-72b-q4fast.v3.latent"
        exe_72b = ART / "compiled-qwen25-72b-stream"
        compile_and_bundle("Qwen/Qwen2.5-72B-Instruct", "q4_repack_fast", pkg_72b, exe_72b, zstd_level=0)

        for mode, bud, drop in [
            ("pread-ring", 0, True),
            ("mmap-evict", 0, False),
            ("hybrid", 4096, True),
        ]:
            row = run_isolated_mode(exe_72b, mode, max_tokens=4, ram_budget_mib=bud, drop_cache=drop, is_bundled=True)
            if row:
                row["suite"] = "qwen25-72b-q4fast-gt-30gb-ram"
                all_rows.append(row)

    out_path = RES / ("p3_stream_v3_isolated.json" if which == "all" else f"p3_stream_v3_{which}.json")
    out_path.write_text(json.dumps(all_rows, indent=2))
    print(f"\nWrote {out_path} ({len(all_rows)} isolated subprocess runs)")


if __name__ == "__main__":
    main()
