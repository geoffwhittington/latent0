#!/usr/bin/env python3
"""24-hour continuous worker churn & verified inference soak harness for Latent0.

Continuously joins, gracefully stops (SIGTERM), abruptly crashes (SIGKILL), and rejoins
contributor workers against a live Latent0 API while issuing real private verified inference
requests across one or more models.

Writes live telemetry to:
  <out-dir>/soak.pid       — PID for clean shutdown (SIGTERM cleans up all workers)
  <out-dir>/events.jsonl   — structured append-only event log
  <out-dir>/status.md      — live summary dashboard updated every cycle

Example (24-hour soak):
  python3 -u scripts/soak-24h.py \
    --api https://api.latent0.com \
    --binary ./target/release/latent0 \
    --token "$LATENT0_API_TOKEN" \
    --models "HuggingFaceTB/SmolLM2-135M-Instruct,HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen2.5-1.5B-Instruct" \
    --duration-hours 24 \
    --out-dir /tmp/l0-soak-24h
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROMPTS = [
    "In one sentence, explain why distributed private inference protects user prompts.",
    "List three tradeoffs of multi-party secret sharing in neural network inference.",
    "What is the capital of Finland, and what is it known for?",
    "Briefly explain how UDP hole punching establishes direct peer-to-peer links.",
    "Why does bandwidth-aware scheduling matter more for 7B models than 135M models?",
    "Summarize the role of Freivalds verification in untrusted matrix multiplication.",
]


@dataclass
class ManagedWorker:
    slot: int
    name: str
    proc: subprocess.Popen
    log_path: Path
    started_at: float
    home_dir: Path


@dataclass
class SoakStats:
    started_at: float = field(default_factory=time.time)
    requests_total: int = 0
    requests_ok: int = 0
    requests_failed: int = 0
    verification_failures: int = 0
    worker_joins: int = 0
    worker_graceful_leaves: int = 0
    worker_sigkill_crashes: int = 0
    model_latencies: dict[str, list[float]] = field(default_factory=dict)
    recent_events: list[str] = field(default_factory=list)


STOP_REQUESTED = False


def handle_signal(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_event(events_path: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", utc_now())
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def fetch_overview(api_url: str, timeout: float = 8.0) -> dict[str, Any] | None:
    url = api_url.rstrip("/") + "/v1/stats/public"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def start_worker(
    binary: Path,
    api_url: str,
    token: str,
    slot: int,
    out_dir: Path,
    shared_cache_dir: Path,
    mem_mib: int,
    threads: int,
    cache_mib: int,
    use_cap: bool,
) -> ManagedWorker:
    suffix = f"{int(time.time()) % 100000:05d}"
    name = f"soak-w{slot}-{suffix}"
    wdir = out_dir / f"worker-{slot}"
    wdir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"worker-{slot}.log"
    log_fh = log_path.open("a", encoding="utf-8")
    log_fh.write(f"\n=== [{utc_now()}] starting {name} ===\n")
    log_fh.flush()

    cmd = [
        str(binary),
        "contribute",
        "--api-url",
        api_url,
        "--token",
        token,
        "--name",
        name,
        "--workers",
        "1",
        "--slots",
        "2",
        "--memory-mib",
        str(mem_mib),
        "--cache-mib",
        str(cache_mib),
        "--threads",
        str(threads),
        "--shared-cache-dir",
        str(shared_cache_dir),
    ]
    if use_cap and shutil.which("nice"):
        cmd = ["nice", "-n", "10"] + cmd

    env = os.environ.copy()
    env.setdefault("LATENT0_REGISTRY_URL", "https://registry.latent0.com")
    env.setdefault("LATENT0_REGISTRY_DIR", str(Path.home() / ".config" / "latent0" / "registry"))
    env["LATENT0_WORKERS_ROOT"] = str(wdir / "workers-root")
    env["LATENT0_CACHE_DIR"] = str(out_dir / "shared-shard-cache")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    return ManagedWorker(
        slot=slot,
        name=name,
        proc=proc,
        log_path=log_path,
        started_at=time.time(),
        home_dir=wdir,
    )


def stop_worker(w: ManagedWorker, abrupt_kill: bool) -> float:
    t0 = time.time()
    if w.proc.poll() is None:
        sig = signal.SIGKILL if abrupt_kill else signal.SIGTERM
        try:
            os.killpg(w.proc.pid, sig)
        except ProcessLookupError:
            pass
        try:
            w.proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(w.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            w.proc.wait(timeout=5.0)
    return time.time() - t0


def run_inference_request(
    binary: Path,
    api_url: str,
    token: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int,
    out_dir: Path,
) -> dict[str, Any]:
    report_path = out_dir / "last-report.json"
    if report_path.exists():
        report_path.unlink()
    cmd = [
        str(binary),
        "run",
        "--api-url",
        api_url,
        "--token",
        token,
        "--model",
        model,
        "--max-tokens",
        str(max_tokens),
        "--report",
        str(report_path),
        prompt,
    ]
    env = os.environ.copy()
    env.setdefault("LATENT0_REGISTRY_URL", "https://registry.latent0.com")
    env.setdefault("LATENT0_REGISTRY_DIR", str(Path.home() / ".config" / "latent0" / "registry"))
    env["LATENT0_REPORT_PATH"] = str(report_path)

    t0 = time.time()
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        wall = time.time() - t0
        ok = res.returncode == 0
        stderr_tail = (res.stderr or "").strip().splitlines()[-4:]
        stdout_text = (res.stdout or "").strip()
        verif_fail = 0
        receipts = 0
        used_direct = False
        udp_links = 0
        if report_path.exists():
            try:
                raw = json.loads(report_path.read_text(encoding="utf-8"))
                rep = raw.get("report", raw)
                ss = rep.get("stats", {}).get("secret_sharing", {})
                ver = ss.get("verified", {}) or {}
                verif_fail = int(ver.get("receipts_rejected", 0) or 0) + int(ss.get("mac_failures", 0) or 0)
                receipts = int(ver.get("receipts_verified", 0) or 0)
                used_direct = bool(rep.get("used_direct", False))
                udp_links = int(rep.get("udp_direct_links_used", 0) or 0)
            except Exception:
                pass
        return {
            "ok": ok,
            "rc": res.returncode,
            "wall_s": round(wall, 3),
            "model": model,
            "verification_failures": verif_fail,
            "verified_receipts": receipts,
            "used_direct": used_direct,
            "udp_direct_links_used": udp_links,
            "output_preview": stdout_text[:120].replace("\n", " "),
            "stderr_tail": " | ".join(stderr_tail),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "rc": -1,
            "wall_s": round(time.time() - t0, 3),
            "model": model,
            "verification_failures": 0,
            "verified_receipts": 0,
            "used_direct": False,
            "udp_direct_links_used": 0,
            "output_preview": "",
            "stderr_tail": f"timeout after {timeout_s}s",
        }


def write_status_md(
    status_path: Path,
    stats: SoakStats,
    workers: dict[int, ManagedWorker],
    overview: dict[str, Any] | None,
    target_end: float,
    api_url: str,
    models: list[str],
) -> None:
    now = time.time()
    elapsed_s = max(1.0, now - stats.started_at)
    rem_s = max(0.0, target_end - now)
    sr = (100.0 * stats.requests_ok / stats.requests_total) if stats.requests_total else 0.0
    ov_online = overview.get("online_workers", overview.get("workers_online", "?")) if overview else "unreachable"
    ov_tasks = overview.get("total_tasks", overview.get("completed_tasks", "?")) if overview else "?"

    lines = [
        "# Latent0 24-Hour Continuous Churn Soak Status",
        "",
        f"- **Updated (UTC):** `{utc_now()}`",
        f"- **API:** `{api_url}`",
        f"- **Models:** `{', '.join(models)}`",
        f"- **Elapsed:** `{elapsed_s / 3600.0:.2f} h` (`{elapsed_s:.0f}s`) | **Remaining:** `{rem_s / 3600.0:.2f} h`",
        f"- **Managed Local Workers Active:** `{len(workers)}` ({', '.join(w.name for w in workers.values()) or 'none'})",
        f"- **Live API Overview:** online_workers=`{ov_online}`, total_tasks=`{ov_tasks}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests Total | {stats.requests_total} |",
        f"| Requests Succeeded | {stats.requests_ok} ({sr:.1f}%) |",
        f"| Requests Failed | {stats.requests_failed} |",
        f"| Verification Failures | {stats.verification_failures} |",
        f"| Worker Joins | {stats.worker_joins} |",
        f"| Graceful Leaves (SIGTERM) | {stats.worker_graceful_leaves} |",
        f"| Abrupt Crashes (SIGKILL) | {stats.worker_sigkill_crashes} |",
        "",
        "## Per-Model Latency",
        "",
        "| Model | Samples | Median Wall | P95 Wall | Min / Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models:
        xs = stats.model_latencies.get(m, [])
        if not xs:
            lines.append(f"| `{m}` | 0 | - | - | - |")
        else:
            sxs = sorted(xs)
            med = statistics.median(sxs)
            p95 = sxs[min(len(sxs) - 1, int(0.95 * len(sxs)))]
            lines.append(f"| `{m}` | {len(xs)} | {med:.2f}s | {p95:.2f}s | {sxs[0]:.2f}s / {sxs[-1]:.2f}s |")

    lines.append("")
    lines.append("## Recent Events")
    lines.append("")
    for ev in stats.recent_events[-15:]:
        lines.append(f"- {ev}")
    status_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Latent0 24-hour continuous churn & verified inference soak harness.")
    ap.add_argument("--api", default="https://api.latent0.com")
    ap.add_argument("--binary", default="./target/release/latent0")
    ap.add_argument("--token", default=os.environ.get("LATENT0_API_TOKEN", ""))
    ap.add_argument("--contrib-token", default=os.environ.get("LATENT0_CONTRIB_TOKEN", ""), help="Contributor token for workers (defaults to --token)")
    ap.add_argument("--models", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--duration-hours", type=float, default=24.0)
    ap.add_argument("--duration-seconds", type=float, default=None, help="Override duration in seconds (for fast validation)")
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--memory-mib", type=int, default=2048)
    ap.add_argument("--cache-mib", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--request-timeout-s", type=int, default=180)
    ap.add_argument("--request-interval-s", type=float, default=15.0)
    ap.add_argument("--churn-interval-s", type=float, default=45.0)
    ap.add_argument("--out-dir", default="/tmp/l0-soak-24h")
    ap.add_argument("--shared-cache-dir", default=str(Path.home() / ".cache" / "latent0-live-shards"))
    ap.add_argument("--manage-vm", default="", help="Optional GCE VM name to start on launch and stop on exit (e.g. latent0-stable)")
    ap.add_argument("--vm-zone", default="europe-west1-b")
    ap.add_argument("--vm-project", default="latent0")
    args = ap.parse_args()

    if not args.token:
        print("ERROR: --token or LATENT0_API_TOKEN is required", file=sys.stderr)
        return 2

    binary = Path(args.binary).resolve()
    if not binary.exists():
        print(f"ERROR: binary not found: {binary}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_path = out_dir / "soak.pid"
    events_path = out_dir / "events.jsonl"
    status_path = out_dir / "status.md"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    duration_s = args.duration_seconds if args.duration_seconds is not None else args.duration_hours * 3600.0
    target_end = time.time() + duration_s
    stats = SoakStats()
    workers: dict[int, ManagedWorker] = {}

    def record_summary(line: str) -> None:
        ts_line = f"`{utc_now()}` {line}"
        stats.recent_events.append(ts_line)
        stats.recent_events = stats.recent_events[-50:]
        print(ts_line, flush=True)

    contrib_token = args.contrib_token or args.token
    shared_cache_dir = Path(args.shared_cache_dir)
    shared_cache_dir.mkdir(parents=True, exist_ok=True)
    gcloud_bin = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud")
    try:
        if args.manage_vm:
            record_summary(f"VM_START starting {args.manage_vm} ({args.vm_project}/{args.vm_zone})...")
            subprocess.run(
                [gcloud_bin, "compute", "instances", "start", args.manage_vm, f"--project={args.vm_project}", f"--zone={args.vm_zone}", "--quiet"],
                check=True,
            )
            # Wait up to 90s for API health
            health_url = args.api.rstrip("/") + "/health"
            for _ in range(45):
                try:
                    with urllib.request.urlopen(health_url, timeout=3.0) as r:
                        if r.status == 200:
                            record_summary(f"VM_READY {health_url} healthy")
                            break
                except Exception:
                    time.sleep(2.0)

        # Boot initial pool of max_workers
        for slot in range(1, args.max_workers + 1):
            w = start_worker(binary, args.api, contrib_token, slot, out_dir, shared_cache_dir, args.memory_mib, args.threads, args.cache_mib, True)
            workers[slot] = w
            stats.worker_joins += 1
            append_event(events_path, {"type": "worker_join", "slot": slot, "name": w.name, "pid": w.proc.pid})
            record_summary(f"JOIN {w.name} (pid={w.proc.pid})")

        # Wait briefly for initial registration/heartbeats
        time.sleep(min(8.0, duration_s * 0.15))

        next_req = time.time()
        next_churn = time.time() + args.churn_interval_s
        churn_cycle = 0
        req_idx = 0

        while not STOP_REQUESTED and time.time() < target_end:
            now = time.time()

            # Detect any unexpected worker crash
            for slot in list(workers.keys()):
                w = workers[slot]
                if w.proc.poll() is not None:
                    rc = w.proc.returncode
                    append_event(events_path, {"type": "worker_unexpected_exit", "slot": slot, "name": w.name, "rc": rc})
                    record_summary(f"UNEXPECTED_EXIT {w.name} rc={rc} -> restarting")
                    del workers[slot]
                    nw = start_worker(binary, args.api, contrib_token, slot, out_dir, shared_cache_dir, args.memory_mib, args.threads, args.cache_mib, True)
                    workers[slot] = nw
                    stats.worker_joins += 1

            # Scheduled churn event
            if now >= next_churn:
                churn_cycle += 1
                phase = churn_cycle % 4
                if phase == 1 and len(workers) > 1:
                    # Graceful SIGTERM leave of one worker
                    slot = sorted(workers.keys())[-1]
                    w = workers.pop(slot)
                    exit_s = stop_worker(w, abrupt_kill=False)
                    stats.worker_graceful_leaves += 1
                    append_event(events_path, {"type": "worker_graceful_leave", "slot": slot, "name": w.name, "exit_s": round(exit_s, 3)})
                    record_summary(f"GRACEFUL_LEAVE {w.name} in {exit_s:.2f}s (active={len(workers)})")
                elif phase == 2 and len(workers) > 1:
                    # Abrupt SIGKILL crash -> tests fast crash reaping & single-worker fallback!
                    slot = sorted(workers.keys())[-1]
                    w = workers.pop(slot)
                    exit_s = stop_worker(w, abrupt_kill=True)
                    stats.worker_sigkill_crashes += 1
                    append_event(events_path, {"type": "worker_sigkill_crash", "slot": slot, "name": w.name})
                    record_summary(f"SIGKILL_CRASH {w.name} (active={len(workers)})")
                else:
                    # Rejoin missing slots back to max_workers
                    missing = [s for s in range(1, args.max_workers + 1) if s not in workers]
                    for slot in missing:
                        nw = start_worker(binary, args.api, contrib_token, slot, out_dir, shared_cache_dir, args.memory_mib, args.threads, args.cache_mib, True)
                        workers[slot] = nw
                        stats.worker_joins += 1
                        append_event(events_path, {"type": "worker_rejoin", "slot": slot, "name": nw.name, "pid": nw.proc.pid})
                        record_summary(f"REJOIN {nw.name} (active={len(workers)})")
                next_churn = time.time() + args.churn_interval_s

            # Scheduled verified inference request
            if now >= next_req:
                model = models[req_idx % len(models)]
                prompt = PROMPTS[req_idx % len(PROMPTS)]
                req_idx += 1
                res = run_inference_request(
                    binary,
                    args.api,
                    args.token,
                    model,
                    prompt,
                    args.max_tokens,
                    args.request_timeout_s,
                    out_dir,
                )
                stats.requests_total += 1
                stats.verification_failures += res["verification_failures"]
                if res["ok"]:
                    stats.requests_ok += 1
                    stats.model_latencies.setdefault(model, []).append(res["wall_s"])
                    record_summary(
                        f"REQ_OK [{model}] {res['wall_s']:.2f}s direct={res['used_direct']} udp={res['udp_direct_links_used']} out={res['output_preview']!r}"
                    )
                else:
                    stats.requests_failed += 1
                    record_summary(
                        f"REQ_FAIL [{model}] rc={res['rc']} {res['wall_s']:.2f}s err={res['stderr_tail']!r}"
                    )
                append_event(events_path, {"type": "request", "active_workers": len(workers), **res})
                overview = fetch_overview(args.api)
                write_status_md(status_path, stats, workers, overview, target_end, args.api, models)
                next_req = time.time() + args.request_interval_s

            time.sleep(1.0)
    finally:
        record_summary("SHUTDOWN cleaning up all managed workers...")
        for slot in list(workers.keys()):
            w = workers.pop(slot)
            stop_worker(w, abrupt_kill=False)
        overview = fetch_overview(args.api)
        write_status_md(status_path, stats, workers, overview, target_end, args.api, models)
        if pid_path.exists():
            pid_path.unlink()
        if args.manage_vm:
            record_summary(f"VM_STOP shutting down {args.manage_vm}...")
            subprocess.run(
                [gcloud_bin, "compute", "instances", "stop", args.manage_vm, f"--project={args.vm_project}", f"--zone={args.vm_zone}", "--quiet"],
                check=False,
            )

    return 0 if (stats.verification_failures == 0 and stats.requests_ok > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
