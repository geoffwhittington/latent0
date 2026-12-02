#!/usr/bin/env python3
"""Run Latent0 cloud benchmarks on ephemeral GCP VMs (used both by GitHub Actions
and directly from local machines / agents with `gcloud` authenticated).

Every worker runs on its own separate GCE VM (never co-located on the bench VM).
Collects full VM logs (control-plane + every worker VM), Peak RAM per worker,
TTFT, tok/s, verification failures, network bytes, and estimated cloud cost.

Examples:
  # Preview plan & estimated cost without creating VMs:
  python3 scripts/run-cloud-bench.py --label bench:smollm2-135m-3w --dry-run

  # Run locally (saves all summaries + VM logs under ./bench-artifacts/, does NOT upload to GCS):
  python3 scripts/run-cloud-bench.py --label bench:smollm2-135m-3w --workers 3

  # Compare multiple completed benchmark summary JSONs side by side:
  python3 scripts/run-cloud-bench.py --compare /tmp/bench-3w/...-summary.json /tmp/bench-4w/...-summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Approximate europe-west1 on-demand hourly rates for control-plane VMs (USD/hr)
CTRL_HOURLY_USD = {
    "e2-standard-4": 0.147,
    "c3-standard-8": 0.418,
}


def parse_env_file(path: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def default_profile_for(model: dict) -> str:
    mem = int((model.get("scheduler_estimates") or {}).get("min_worker_mem_mib") or 2048)
    if mem <= 2048:
        return "cpu-1t-2g"
    if mem <= 4096:
        return "cpu-2t-4g"
    if mem <= 8192:
        return "cpu-4t-8g"
    return "cpu-8t-32g"


def human_bytes(n: int | float | None) -> str:
    if n is None:
        return "n/a"
    v = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(v) < 1024.0 or unit == "GiB":
            return f"{v:.2f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024.0
    return f"{v:.2f} GiB"


def build_plan(
    labels_raw: str,
    *,
    strict_prefix: bool = False,
    workers_override: int | None = None,
    profile_override: str | None = None,
) -> list[dict]:
    if strict_prefix:
        requested = [x.strip() for x in labels_raw.split(",") if x.strip().startswith("bench:")]
    else:
        requested = []
        for part in labels_raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            requested.append(tok if tok.startswith("bench:") else f"bench:{tok}")

    models = {
        m["key"]: m
        for m in json.loads((REPO_ROOT / "models.json").read_text(encoding="utf-8"))["models"]
    }
    cat = json.loads((REPO_ROOT / "bench-catalog.json").read_text(encoding="utf-8"))
    scenarios = {s["label"]: s for s in cat["scenarios"]}
    scenarios_by_model: dict[str, dict] = {}
    for s in cat["scenarios"]:
        scenarios_by_model.setdefault(s["model_key"], s)
    max_total = float(cat["max_total_budget_usd"])

    queue: list[dict] = []
    total_budget = 0.0
    for lbl in requested:
        sc = scenarios.get(lbl)
        if sc is not None:
            sc = dict(sc)
        else:
            body = lbl.removeprefix("bench:")
            m_dyn = re.match(r"^(.+)-(\d+)w$", body)
            parsed_workers = None
            if m_dyn and m_dyn.group(1) in models:
                mkey = m_dyn.group(1)
                parsed_workers = int(m_dyn.group(2))
            else:
                mkey = body
            m = models.get(mkey)
            if m is None:
                queue.append({"label": lbl, "status": "unsupported", "reason": "unknown_label"})
                continue
            ref_sc = scenarios_by_model.get(mkey)
            est = m.get("scheduler_estimates") or {}
            default_w = parsed_workers or (
                int(ref_sc["worker_count"])
                if ref_sc
                else max(3, int(est.get("recommended_pieces") or 1) * int(est.get("recommended_parties") or 3))
            )
            sc = {
                "label": lbl,
                "model_key": mkey,
                "test_ids": list(ref_sc["test_ids"]) if ref_sc else ["text-short-next-token", "text-decode-4"],
                "required_capabilities": list(ref_sc["required_capabilities"]) if ref_sc else ["text", "verified"],
                "worker_profile": ref_sc["worker_profile"] if ref_sc else default_profile_for(m),
                "worker_count": default_w,
                "budget_usd": float(ref_sc["budget_usd"]) if ref_sc else float(cat["default_budget_usd"]),
                "max_runtime_min": int(ref_sc["max_runtime_min"]) if ref_sc else 30,
            }

        if workers_override is not None:
            base_w = max(1, int(sc["worker_count"]))
            if workers_override > base_w:
                sc["budget_usd"] = round(float(sc["budget_usd"]) * (workers_override / base_w), 2)
            sc["worker_count"] = workers_override
        if profile_override:
            sc["worker_profile"] = profile_override

        m = models[sc["model_key"]]
        caps = m["capabilities"]
        missing = [c for c in sc["required_capabilities"] if not caps.get(c, False)]
        if missing:
            queue.append({
                "label": lbl,
                "model_key": sc["model_key"],
                "status": "unsupported",
                "reason": f"unsupported_architecture (missing capabilities: {', '.join(missing)})",
            })
        else:
            total_budget += float(sc["budget_usd"])
            queue.append({
                "label": lbl,
                "model_key": sc["model_key"],
                "hf_id": m["hf_id"],
                "kernel_mode": m["kernel"]["mode"],
                "test_ids": sc.get("test_ids", ["text-short-next-token"]),
                "status": "queued",
                "worker_profile": sc["worker_profile"],
                "worker_count": int(sc["worker_count"]),
                "topology_modifier": sc.get("topology_modifier") or {},
                "budget_usd": float(sc["budget_usd"]),
                "max_runtime_min": int(sc["max_runtime_min"]),
            })

    if total_budget > max_total:
        raise SystemExit(
            f"Combined budget ${total_budget:.2f} exceeds max_total_budget_usd ${max_total:.2f}"
        )
    return queue


def find_local_binary(candidates: list[str], name: str) -> pathlib.Path:
    for rel in candidates:
        p = REPO_ROOT / rel
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise SystemExit(
        f"Missing local binary '{name}' (checked: {', '.join(candidates)}). "
        f"Build release binaries first or pass --tarball <release.tar.gz>."
    )


def stage_local_tarball(work_dir: pathlib.Path) -> tuple[pathlib.Path, str]:
    cli_bin = find_local_binary(["target/release/latent0", "latent0"], "latent0")
    coord_bin = find_local_binary(
        ["services/coordinator/target/release/latent0-coordinator", "latent0-coordinator"],
        "latent0-coordinator",
    )
    api_bin = find_local_binary(
        ["services/api/target/release/latent0-api", "latent0-api"],
        "latent0-api",
    )
    sha = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).stdout.strip() or "local"
    dist_name = f"latent0-local-{sha}"
    tar_path = work_dir / f"{dist_name}.tar.gz"
    print(f"Staging local release tarball {tar_path.name} from {cli_bin}, {coord_bin}, {api_bin}...")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(cli_bin, arcname=f"{dist_name}/bin/latent0")
        tf.add(coord_bin, arcname=f"{dist_name}/bin/latent0-coordinator")
        tf.add(api_bin, arcname=f"{dist_name}/bin/latent0-api")
        for f in ("models.json", "tests.json", "bench-catalog.json", "docker-compose.yml"):
            tf.add(REPO_ROOT / f, arcname=f"{dist_name}/{f}")
        for d in ("deploy", "schemas"):
            tf.add(REPO_ROOT / d, arcname=f"{dist_name}/{d}")
    return tar_path, dist_name


def wait_ssh(vm: str, proj: str, vm_zone: str, attempts: int = 36) -> None:
    auth_failures = 0
    last_err = ""
    for _ in range(attempts):
        res = subprocess.run(
            [
                "gcloud", "compute", "ssh", vm, "--tunnel-through-iap",
                f"--project={proj}", f"--zone={vm_zone}", "--quiet", "--command=true",
            ],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            return
        last_err = (res.stderr or res.stdout or "").strip()
        if "4033" in last_err or "not authorized" in last_err.lower():
            auth_failures += 1
            if auth_failures >= 3:
                raise RuntimeError(
                    f"IAP SSH not authorized on {vm} ({vm_zone}) — ensure the active account has "
                    f"roles/iap.tunnelResourceAccessor on project '{proj}'. Error: {last_err[-400:]}"
                )
        time.sleep(5)
    raise RuntimeError(f"Timed out waiting for IAP SSH on {vm} ({vm_zone}): {last_err[-400:]}")


def collect_worker_metrics_and_logs(
    w_name: str,
    w_zone: str,
    proj: str,
    dest_logs_dir: pathlib.Path,
) -> dict:
    """Pull worker process peak RAM (VmHWM), RSS, network counters, and full logs from a worker VM."""
    dest_logs_dir.mkdir(parents=True, exist_ok=True)
    probe_py = """\
import json, pathlib, socket, subprocess

pids = subprocess.run(
    ["pgrep", "-f", "/tmp/latent0 contribute"],
    capture_output=True, text=True, check=False,
).stdout.split()
peak_kb = 0
rss_kb = 0
for p in pids:
    st = pathlib.Path(f"/proc/{p}/status")
    if st.is_file():
        for line in st.read_text().splitlines():
            if line.startswith("VmHWM:"):
                peak_kb = max(peak_kb, int(line.split()[1]))
            elif line.startswith("VmRSS:"):
                rss_kb = max(rss_kb, int(line.split()[1]))
rx = 0
tx = 0
for line in pathlib.Path("/proc/net/dev").read_text().splitlines()[2:]:
    iface, rest = line.split(":", 1)
    if iface.strip() != "lo":
        parts = rest.split()
        rx += int(parts[0])
        tx += int(parts[8])
print(json.dumps({
    "vm": socket.gethostname(),
    "peak_ram_mib": round(peak_kb / 1024.0, 1),
    "rss_mib": round(rss_kb / 1024.0, 1),
    "os_net_rx_bytes": rx,
    "os_net_tx_bytes": tx,
}))
"""
    metrics: dict = {"vm": w_name, "zone": w_zone}
    try:
        out = subprocess.check_output(
            [
                "gcloud", "compute", "ssh", w_name, "--tunnel-through-iap", "--quiet",
                f"--project={proj}", f"--zone={w_zone}",
                "--command=python3 -",
            ],
            input=probe_py,
            text=True, timeout=60,
        ).strip()
        metrics.update(json.loads(out.splitlines()[-1]))
    except Exception as exc:
        metrics["probe_error"] = str(exc)

    (dest_logs_dir / f"worker-{w_name}-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    for remote_file, local_name in [
        ("/tmp/worker.log", f"worker-{w_name}.log"),
        ("/tmp/worker-signup.log", f"worker-{w_name}-signup.log"),
    ]:
        subprocess.run(
            [
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                f"{w_name}:{remote_file}", str(dest_logs_dir / local_name),
                f"--project={proj}", f"--zone={w_zone}",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    return metrics


def render_comparison_table(summaries: list[dict]) -> str:
    """Render the side-by-side comparison markdown table across runs."""
    cols = []
    for s in summaries:
        w = s.get("worker_count") or s.get("workers_online") or "?"
        cols.append(f"{w} workers ({s.get('model_key', '')})")

    def row(name: str, values: list[str]) -> str:
        return "| " + " | ".join([name, *values]) + " |"

    lines = [
        "| Metric | " + " | ".join(cols) + " |",
        "|---|" + "|".join(["---"] * len(cols)) + "|",
    ]
    def m(s: dict, key: str):
        return (s.get("metrics") or {}).get(key)

    lines.append(row("Status", ["PASS" if s.get("passed") else "FAIL" for s in summaries]))
    lines.append(row("Total execution time", [
        f"{m(s, 'total_execution_s'):.2f}s (wall run {s.get('run_wall_s', 0):.0f}s)" if m(s, "total_execution_s") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Time to first token", [
        f"{m(s, 'ttft_ms'):.1f} ms" if m(s, "ttft_ms") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Tokens/second", [
        f"{m(s, 'tok_per_s'):.3f} tok/s (e2e)" if m(s, "tok_per_s") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Decode tokens/second (once running)", [
        f"{m(s, 'decode_tok_per_s'):.3f} tok/s ({m(s, 'decode_ms_per_tok'):.1f} ms/tok, {m(s, 'decode_tokens')} tok)"
        if m(s, "decode_tok_per_s") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Verification failures", [
        f"{m(s, 'verification_failures')} (verified {m(s, 'receipts_verified')} receipts)"
        for s in summaries
    ]))
    lines.append(row("Peak RAM per worker", [
        f"{m(s, 'peak_ram_per_worker_mib'):.1f} MiB max" if m(s, "peak_ram_per_worker_mib") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Network bytes transferred", [
        f"{human_bytes(m(s, 'net_bytes_transferred'))} wire (+ {human_bytes(m(s, 'cdn_bytes_downloaded'))} CDN)"
        for s in summaries
    ]))
    lines.append(row("Cloud cost per run", [
        f"${m(s, 'cloud_cost_usd'):.4f}" if m(s, "cloud_cost_usd") is not None else "n/a"
        for s in summaries
    ]))
    lines.append(row("Separate worker VMs", [
        f"{len(s.get('worker_vms') or [])} VMs ({s.get('worker_profile', '-')})"
        for s in summaries
    ]))
    return "\n".join(lines)


def execute_plan(
    plan: list[dict],
    *,
    project: str,
    zone: str,
    run_id: str,
    run_prefix: str,
    registry_bucket: str,
    cdn_url: str,
    runs_bucket: str,
    tarball: str | None,
    artifacts_dir: pathlib.Path,
    dry_run: bool,
    upload_runs: bool,
    run_url: str | None,
    decoupled_verifier: bool = False,
    draft_model: str | None = None,
    draft_k: int | None = None,
    dist_fv: bool = False,
    q4: bool = False,
    sparse_moe: bool = False,
    sparse_moe_dense_prefix: int = 0,
    bench_machine_type: str = "e2-standard-4",
    wan_rtt_ms: int = 0,
    wan_rtt_list: list[int] | None = None,
) -> tuple[bool, str]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logs_root = artifacts_dir / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    registry_bucket = registry_bucket.rstrip("/")
    cdn_url = cdn_url.rstrip("/")
    runs_bucket = runs_bucket.rstrip("/")
    runs_bucket_name = runs_bucket.removeprefix("gs://")
    bucket_url = f"https://console.cloud.google.com/storage/browser/{runs_bucket_name}/{run_prefix}?project={project}"

    rows: list[str] = []
    collected_summaries: list[dict] = []
    any_failed = False
    has_supported = any(i["status"] == "queued" for i in plan)
    bench_vm = f"l0b-{run_id}"

    if dry_run:
        for item in plan:
            if item["status"] == "unsupported":
                rows.append(f"| `{item['label']}` | `{item.get('model_key', '-')}` | `unsupported` | {item['reason']} ($0 spent) |")
            else:
                rows.append(
                    f"| `{item['label']}` | `{item['model_key']}` | `dry-run` | "
                    f"profile=`{item['worker_profile']}` x{item['worker_count']} separate VMs, cap=${item['budget_usd']:.2f}, tests={','.join(item['test_ids'])} |"
                )
        summary = "\n".join([
            "### Latent0 Benchmark Status (Dry Run)",
            "",
            "| Label | Model | Status | Details |",
            "|---|---|---|---|",
            *rows,
        ])
        return False, summary

    if not shutil.which("gcloud"):
        raise SystemExit("`gcloud` CLI is required to provision cloud benchmark VMs.")

    env_fleet = os.environ.copy()
    env_fleet["GCP_PROJECT_ID"] = project
    env_fleet["GCP_ZONE"] = zone
    env_fleet["LATENT0_REGISTRY_BUCKET"] = registry_bucket

    def _handle_signal(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    subprocess.run(["bash", str(REPO_ROOT / "scripts/fleet.sh"), "gc"], env=env_fleet, check=False)

    with tempfile.TemporaryDirectory(prefix="l0-cloud-bench-") as tmp_str:
        work_dir = pathlib.Path(tmp_str)
        bench_started = False
        ctrl_t0 = time.monotonic()
        ctrl_machine = bench_machine_type
        try:
            if has_supported:
                if tarball:
                    tarball_path = pathlib.Path(tarball).resolve()
                    if not tarball_path.is_file():
                        raise RuntimeError(f"Tarball not found: {tarball_path}")
                    dist_name = tarball_path.name.removesuffix(".tar.gz")
                else:
                    tarball_path, dist_name = stage_local_tarball(work_dir)
                tarball_name = tarball_path.name

                bin_stage = work_dir / "bin-stage"
                bin_stage.mkdir()
                subprocess.run(
                    [
                        "tar", "-xzf", str(tarball_path),
                        "--strip-components=2", "-C", str(bin_stage),
                        "--wildcards", "*/bin/latent0",
                    ],
                    check=True,
                )
                cli_stage_bin = bin_stage / "latent0"

                tunnel_key = work_dir / "bench_tunnel_key"
                subprocess.run(
                    ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(tunnel_key), "-q"],
                    check=True,
                )
                tls_crt = work_dir / "bench_tls.crt"
                tls_key = work_dir / "bench_tls.key"
                subprocess.run(
                    [
                        "openssl", "req", "-x509", "-newkey", "ec",
                        "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-nodes", "-keyout", str(tls_key), "-out", str(tls_crt),
                        "-days", "1", "-subj", "/CN=latent0-bench",
                    ],
                    check=True,
                    stderr=subprocess.DEVNULL,
                )
                tls_key.chmod(0o600)

                # With the signed thin-client bundle + zero-disk HTTP shard streaming, the bench
                # control plane (coordinator + API + thin client) needs only modest RAM & disk
                # even for 7B/32B/72B models (~0.1-2.5 GB client bundle + ~50 MB fvpool, 0 shards on disk).
                need_big_ctrl = any(i.get("kernel_mode") == "unfused" for i in plan if i["status"] == "queued")
                ctrl_machine = bench_machine_type
                ctrl_disk_gb = 60
                max_ttl = max((i["max_runtime_min"] for i in plan if i["status"] == "queued"), default=45) + 15

                ctrl_t0 = time.monotonic()
                subprocess.run(
                    [
                        "bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-up", bench_vm,
                        "--machine-type", ctrl_machine,
                        "--boot-disk-size", str(ctrl_disk_gb),
                        "--max-runtime-min", str(max_ttl),
                        "--zone", zone,
                    ],
                    env=env_fleet, check=True,
                )
                bench_started = True
                wait_ssh(bench_vm, project, zone)

                bench_internal_ip = subprocess.check_output(
                    [
                        "gcloud", "compute", "instances", "describe", bench_vm,
                        f"--project={project}", f"--zone={zone}",
                        "--format=value(networkInterfaces[0].networkIP)",
                    ],
                    text=True,
                ).strip()
                print(f"Bench control-plane VM {bench_vm} ready at internal IP {bench_internal_ip}")

                subprocess.run(
                    [
                        "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                        str(tarball_path), f"{tunnel_key}.pub", str(tls_crt), str(tls_key),
                        str(REPO_ROOT / "deploy/bench-control-plane.sh"),
                        str(REPO_ROOT / "deploy/bench-run-scenario.py"),
                        str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                        str(REPO_ROOT / "models.json"),
                        str(REPO_ROOT / "tests.json"),
                        f"{bench_vm}:/tmp/", f"--project={project}", f"--zone={zone}",
                    ],
                    check=True,
                )

                decoupled_env = "DECOUPLED_VERIFIER=1 " if decoupled_verifier else ""
                # no draft = an explicit baseline (`latent0 run` defaults to --draft auto)
                draft_env = f"LATENT0_DRAFT_MODEL='{draft_model or 'off'}' "
                if draft_k is not None:
                    draft_env += f"LATENT0_DRAFT_K='{draft_k}' "
                if dist_fv:
                    draft_env += "LATENT0_DIST_FV=1 LATENT0_DIST_FV_BATCH=4 "
                if q4:
                    draft_env += "LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 "
                if sparse_moe:
                    draft_env += "LATENT0_SPARSE_MOE=1 "
                    if sparse_moe_dense_prefix > 0:
                        draft_env += f"LATENT0_SPARSE_MOE_DENSE_PREFIX={sparse_moe_dense_prefix} "
                ctrl_out = subprocess.check_output(
                    [
                        "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                        f"--project={project}", f"--zone={zone}",
                        f"--command=sudo env TARBALL_PATH='/tmp/{tarball_name}' DIST_NAME='{dist_name}' "
                        f"TUNNEL_PUBKEY_PATH='/tmp/bench_tunnel_key.pub' "
                        f"LATENT0_REGISTRY_BUCKET='{registry_bucket}' LATENT0_CDN_URL='{cdn_url}' "
                        f"{decoupled_env}{draft_env}bash /tmp/bench-control-plane.sh",
                    ],
                    text=True,
                )
                print(ctrl_out)
                (logs_root / "ctrl").mkdir(parents=True, exist_ok=True)
                (logs_root / "ctrl" / "bootstrap.log").write_text(ctrl_out, encoding="utf-8")
                m_pub = re.search(r"^COORD_PUB=([0-9a-fA-F]{64})$", ctrl_out, re.MULTILINE)
                if not m_pub:
                    raise RuntimeError("Failed to read COORD_PUB from bench control-plane bootstrap")
                coord_pub = m_pub.group(1)

            for item in plan:
                if item["status"] == "unsupported":
                    rows.append(f"| `{item['label']}` | `{item.get('model_key', '-')}` | `unsupported` | {item['reason']} ($0 spent) |")
                    continue

                safe_lbl = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{item['label']}_w{item['worker_count']}")
                scen_logs = logs_root / safe_lbl
                scen_logs.mkdir(parents=True, exist_ok=True)
                workers: list[tuple[str, str]] = []
                prof = parse_env_file(REPO_ROOT / f"worker-profiles/{item['worker_profile']}.env")
                worker_rate_hr = float(prof.get("ESTIMATED_USD_PER_HR", "0.15"))
                ctrl_rate_hr = CTRL_HOURLY_USD.get(ctrl_machine, 0.20)
                test_ids_csv = ",".join(item.get("test_ids") or ["text-short-next-token"])
                remote_out_dir = f"/opt/latent0/run-artifacts/{safe_lbl}"
                worker_t0 = time.monotonic()
                try:
                    # Cost optimization: pre-stage model shards & warm client HF/verifier pool on
                    # the single bench VM BEFORE provisioning the multi-VM worker fleet.
                    print(f"Pre-staging shards & client verifier for {item['hf_id']} on {bench_vm} before starting worker VMs...")
                    prep_cmd = (
                        f"sudo python3 /tmp/bench-run-scenario.py "
                        f"--prepare-only "
                        f"--label '{item['label']}' "
                        f"--model-key '{item['model_key']}' "
                        f"--hf-id '{item['hf_id']}' "
                        f"--kernel-mode '{item['kernel_mode']}' "
                        f"--test-ids '{test_ids_csv}' "
                        f"--min-workers '{item['worker_count']}' "
                        f"--cdn-url '{cdn_url}' "
                        f"--registry-bucket '{registry_bucket}' "
                        f"--out-dir '{remote_out_dir}'"
                    )
                    prep_res = subprocess.run(
                        [
                            "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                            f"--project={project}", f"--zone={zone}", f"--command={prep_cmd}",
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    (scen_logs / "bench-prepare.log").write_text(
                        (prep_res.stdout or "") + "\n--- STDERR ---\n" + (prep_res.stderr or ""),
                        encoding="utf-8",
                    )
                    print(prep_res.stdout)
                    if prep_res.returncode != 0:
                        if prep_res.stderr:
                            print(prep_res.stderr, file=sys.stderr)
                        raise RuntimeError(f"bench pre-staging failed (exit {prep_res.returncode})")

                    worker_t0 = time.monotonic()
                    up_out = subprocess.check_output(
                        [
                            "bash", str(REPO_ROOT / "scripts/fleet.sh"), "up",
                            item["worker_profile"], str(item["worker_count"]),
                            "--budget-usd", str(item["budget_usd"]),
                            "--max-runtime-min", str(item["max_runtime_min"]),
                            "--zone", zone,
                            "--run-id", run_id,
                        ],
                        env=env_fleet, text=True,
                    )
                    print(up_out)
                    m_prov = re.search(r"^Provisioned:\s+(.+)$", up_out, re.MULTILINE)
                    if not m_prov:
                        raise RuntimeError("Could not parse provisioned worker list from fleet.sh up")
                    workers = []
                    for tok in m_prov.group(1).split():
                        parts = tok.split(":")
                        if len(parts) >= 3:
                            workers.append((parts[0], parts[1], parts[2]))
                        else:
                            workers.append((parts[0], parts[1], item["worker_profile"]))

                    topo_mod = item.get("topology_modifier") or {}
                    malicious_party = topo_mod.get("malicious_party")
                    malicious_vm_name = workers[0][0] if (malicious_party is not None and workers) else None

                    def bootstrap_worker(w: tuple[str, str, str]) -> str:
                        w_name, w_zone, w_prof_name = w
                        w_prof = parse_env_file(REPO_ROOT / f"worker-profiles/{w_prof_name}.env")
                        wait_ssh(w_name, project, w_zone)
                        subprocess.run(
                            [
                                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                                str(cli_stage_bin), str(tunnel_key), str(tls_crt), str(tls_key),
                                str(REPO_ROOT / "deploy/bench-worker-start.sh"),
                                str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                                f"{w_name}:/tmp/", f"--project={project}", f"--zone={w_zone}",
                            ],
                            check=True,
                        )
                        mal_env = "WORKER_MALICIOUS_MODE='weights' " if (malicious_vm_name and w_name == malicious_vm_name) else ""
                        # per-worker RTT (--wan-rtt-ms-list: entry i for worker i, the last repeats)
                        w_rtt = wan_rtt_ms
                        if wan_rtt_list:
                            w_idx = workers.index(w)
                            w_rtt = wan_rtt_list[min(w_idx, len(wan_rtt_list) - 1)]
                        wan_env = f"WAN_RTT_MS='{w_rtt}' " if w_rtt > 0 else ""
                        env_cmd = (
                            f"BENCH_INTERNAL_IP='{bench_internal_ip}' "
                            f"COORD_PUB='{coord_pub}' "
                            f"WORKER_THREADS='{w_prof.get('WORKER_THREADS', '1')}' "
                            f"WORKER_MEM_MIB='{w_prof.get('WORKER_MEM_MIB', '2048')}' "
                            f"WORKER_CACHE_MIB='{w_prof.get('WORKER_CACHE_MIB', '4096')}' "
                            f"WORKER_SESSIONS='{w_prof.get('WORKER_SESSIONS', '1')}' "
                            f"WORKER_GPU='{w_prof.get('WORKER_GPU', '')}' "
                            f"{wan_env}{mal_env}"
                            f"bash /tmp/bench-worker-start.sh"
                        )
                        return subprocess.check_output(
                            [
                                "gcloud", "compute", "ssh", w_name, "--tunnel-through-iap", "--quiet",
                                f"--project={project}", f"--zone={w_zone}", f"--command={env_cmd}",
                            ],
                            text=True,
                        )

                    print(f"Bootstrapping {len(workers)} separate worker VM(s) in parallel...")
                    if malicious_vm_name:
                        print(f"[Security gate] Injecting malicious weight-tampering worker on {malicious_vm_name} (mode=weights)!")
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
                        for out in pool.map(bootstrap_worker, workers):
                            print(out.strip())

                    # Optional mid-inference worker-kill failure injection (S5 multi-VM recovery gate)
                    kill_after = topo_mod.get("kill_worker_after_s")
                    kill_stop = False
                    kill_info: dict = {}

                    def _inject_kill() -> None:
                        deadline = time.monotonic() + 300
                        target_vm: tuple[str, str] | None = None
                        while time.monotonic() < deadline and not kill_stop:
                            out = subprocess.run(
                                [
                                    "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                                    f"--project={project}", f"--zone={zone}",
                                    "--command=grep 'reserved .* credits; quorum' /opt/latent0/logs/api.log | tail -n 1 || true",
                                ],
                                capture_output=True, text=True, check=False,
                            ).stdout.strip()
                            if out:
                                for w_name, w_zone, _w_prof in workers:
                                    if w_name in out:
                                        target_vm = (w_name, w_zone)
                                        break
                                if target_vm:
                                    break
                            time.sleep(2)
                        if not target_vm or kill_stop:
                            return
                        print(f"[S5 recovery] Session active; waiting {kill_after}s before hard-stopping worker VM {target_vm[0]}...")
                        time.sleep(float(kill_after))
                        if kill_stop:
                            return
                        print(f"[S5 recovery] Hard-stopping active worker VM {target_vm[0]} ({target_vm[1]}) mid-inference!")
                        subprocess.run(
                            ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "kill", target_vm[0], "--zone", target_vm[1]],
                            env=env_fleet, check=False,
                        )
                        kill_info["killed_vm"] = target_vm[0]
                        kill_info["killed_after_s"] = kill_after

                    kill_thread = None
                    if kill_after is not None:
                        import threading
                        kill_thread = threading.Thread(target=_inject_kill, daemon=True)
                        kill_thread.start()

                    bench_cmd = (
                        f"sudo python3 /tmp/bench-run-scenario.py "
                        f"--label '{item['label']}' "
                        f"--model-key '{item['model_key']}' "
                        f"--hf-id '{item['hf_id']}' "
                        f"--kernel-mode '{item['kernel_mode']}' "
                        f"--test-ids '{test_ids_csv}' "
                        f"--min-workers '{item['worker_count']}' "
                        f"--cdn-url '{cdn_url}' "
                        f"--registry-bucket '{registry_bucket}' "
                        f"{'--expect-cheater ' if malicious_vm_name else ''}"
                        f"--out-dir '{remote_out_dir}'"
                    )
                    res = subprocess.run(
                        [
                            "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                            f"--project={project}", f"--zone={zone}", f"--command={bench_cmd}",
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    kill_stop = True
                    if kill_thread is not None:
                        kill_thread.join(timeout=10)
                    (scen_logs / "bench-run.log").write_text(
                        (res.stdout or "") + "\n--- STDERR ---\n" + (res.stderr or ""),
                        encoding="utf-8",
                    )
                    print(res.stdout)
                    if res.stderr:
                        print(res.stderr, file=sys.stderr)

                    # Collect peak RAM + full logs from EVERY separate worker VM before tearing them down
                    print(f"Collecting logs & peak RAM metrics from {len(workers)} worker VM(s)...")
                    def _collect_one(w: tuple[str, str, str]) -> dict:
                        res_m = collect_worker_metrics_and_logs(w[0], w[1], project, scen_logs)
                        res_m["profile"] = w[2]
                        return res_m

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
                        worker_metrics = list(pool.map(_collect_one, workers))

                    # Pull full scenario artifacts (summary.json + per-request reports) from bench VM
                    local_scen_dir = artifacts_dir / safe_lbl
                    local_scen_dir.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "gcloud", "compute", "scp", "--recurse", "--tunnel-through-iap", "--quiet",
                            f"{bench_vm}:{remote_out_dir}/.", str(local_scen_dir),
                            f"--project={project}", f"--zone={zone}",
                        ],
                        check=False,
                    )
                    local_summary = local_scen_dir / "summary.json"
                    top_summary = artifacts_dir / f"{safe_lbl}-summary.json"

                    worker_wall_s = time.monotonic() - worker_t0
                    total_run_s = time.monotonic() - ctrl_t0
                    total_worker_rate_hr = sum(
                        float(parse_env_file(REPO_ROOT / f"worker-profiles/{w[2]}.env").get("ESTIMATED_USD_PER_HR", str(worker_rate_hr)))
                        for w in workers
                    )
                    cloud_cost_usd = round(
                        (total_run_s / 3600.0) * ctrl_rate_hr
                        + (worker_wall_s / 3600.0) * total_worker_rate_hr,
                        4,
                    )
                    peak_rams = [float(m["peak_ram_mib"]) for m in worker_metrics if "peak_ram_mib" in m]
                    peak_ram_max = round(max(peak_rams), 1) if peak_rams else None

                    if local_summary.is_file():
                        s = json.loads(local_summary.read_text(encoding="utf-8"))
                        s["worker_count"] = item["worker_count"]
                        s["worker_profile"] = item["worker_profile"]
                        s["ctrl_vm"] = {"name": bench_vm, "machine_type": ctrl_machine, "zone": zone}
                        s["worker_vms"] = worker_metrics
                        if kill_info:
                            s["fault_injection"] = kill_info
                        s["run_wall_s"] = round(total_run_s, 1)
                        s["logs_dir"] = str(scen_logs)
                        s.setdefault("metrics", {})
                        s["metrics"]["peak_ram_per_worker_mib"] = peak_ram_max
                        s["metrics"]["cloud_cost_usd"] = cloud_cost_usd
                        enriched = json.dumps(s, indent=2) + "\n"
                        local_summary.write_text(enriched, encoding="utf-8")
                        top_summary.write_text(enriched, encoding="utf-8")
                        collected_summaries.append(s)

                        # Push enriched summary + worker logs back to bench VM if --upload-runs will push to GCS
                        if upload_runs:
                            subprocess.run(
                                [
                                    "gcloud", "compute", "scp", "--recurse", "--tunnel-through-iap", "--quiet",
                                    str(top_summary), str(scen_logs),
                                    f"{bench_vm}:{remote_out_dir}/",
                                    f"--project={project}", f"--zone={zone}",
                                ],
                                check=False,
                            )

                        passed_n = s.get("tests_passed", 0)
                        total_n = s.get("tests_total", 0)
                        m = s["metrics"]
                        if res.returncode == 0 and s.get("passed"):
                            dec_tps = m.get("decode_tok_per_s")
                            dec_tag = f", decode={dec_tps:.3f} tok/s" if dec_tps is not None else ""
                            rows.append(
                                f"| `{item['label']}` | `{item['model_key']}` | `passed` | "
                                f"{passed_n}/{total_n} tests, TTFT={m.get('ttft_ms')}ms, e2e={m.get('tok_per_s', 0):.3f} tok/s{dec_tag}, "
                                f"peakRAM={peak_ram_max}MiB, net={human_bytes(m.get('net_bytes_transferred'))}, "
                                f"verif_fail={m.get('verification_failures', 0)}, cost=${cloud_cost_usd:.4f} ({len(workers)} VMs) |"
                            )
                        else:
                            any_failed = True
                            errs = [
                                r.get("error") or "; ".join(r.get("failures", []))
                                for r in s.get("results", []) if not r.get("passed")
                            ]
                            rows.append(
                                f"| `{item['label']}` | `{item['model_key']}` | `failed` | "
                                f"{passed_n}/{total_n} passed: {'; '.join(errs)[:200]} |"
                            )
                    else:
                        any_failed = True
                        rows.append(
                            f"| `{item['label']}` | `{item['model_key']}` | `failed` | "
                            f"benchmark runner exited {res.returncode} (no summary.json; see {scen_logs}) |"
                        )
                except Exception as exc:
                    any_failed = True
                    rows.append(f"| `{item['label']}` | `{item['model_key']}` | `failed` | {exc} |")
                finally:
                    if workers:
                        subprocess.run(
                            ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "down", "--run-id", run_id],
                            env=env_fleet, check=False,
                        )
        finally:
            if bench_started:
                # Always pull control-plane VM logs (coordinator, api, verifier, signup) + process RAM locally before teardown
                ctrl_logs_dir = logs_root / "ctrl"
                ctrl_logs_dir.mkdir(parents=True, exist_ok=True)
                ctrl_probe = """\
import json, pathlib, subprocess
out = {}
for name, pat in [("api", "latent0-api"), ("coordinator", "latent0-coordinator"), ("verifier", "serve-client")]:
    pids = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, check=False).stdout.split()
    hwm, rss = 0, 0
    for p in pids:
        st = pathlib.Path(f"/proc/{p}/status")
        if st.is_file():
            for ln in st.read_text().splitlines():
                if ln.startswith("VmHWM:"): hwm = max(hwm, int(ln.split()[1]))
                elif ln.startswith("VmRSS:"): rss = max(rss, int(ln.split()[1]))
    if pids:
        out[name] = {"pids": len(pids), "peak_ram_mib": round(hwm / 1024.0, 1), "rss_mib": round(rss / 1024.0, 1)}
print(json.dumps(out))
"""
                try:
                    proc_ram = subprocess.check_output(
                        [
                            "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                            f"--project={project}", f"--zone={zone}", "--command=python3 -",
                        ],
                        input=ctrl_probe, text=True, timeout=30,
                    ).strip()
                    (ctrl_logs_dir / "ctrl-process-ram.json").write_text(proc_ram + "\n", encoding="utf-8")
                    print(f"Control-plane process RAM: {proc_ram}")
                except Exception:
                    pass
                for remote_log in ("coordinator.log", "api.log", "verifier.log", "signup.log"):
                    subprocess.run(
                        [
                            "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                            f"{bench_vm}:/opt/latent0/logs/{remote_log}", str(ctrl_logs_dir / remote_log),
                            f"--project={project}", f"--zone={zone}",
                        ],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                    )
                if upload_runs:
                    subprocess.run(
                        [
                            "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
                            f"--project={project}", f"--zone={zone}",
                            "--command=sudo mkdir -p /opt/latent0/run-artifacts/ctrl-logs && sudo cp /opt/latent0/logs/*.log /opt/latent0/run-artifacts/ctrl-logs/ 2>/dev/null || true",
                        ],
                        check=False,
                    )
                    subprocess.run(
                        [
                            "bash", str(REPO_ROOT / "scripts/fleet.sh"), "upload-run",
                            bench_vm, run_prefix, "--runs-bucket", runs_bucket, "--zone", zone,
                        ],
                        env=env_fleet, check=False,
                    )
                subprocess.run(
                    ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-down", bench_vm, "--zone", zone],
                    env=env_fleet, check=False,
                )

    final_icon = "🔴 **Failed**" if any_failed else ("🟢 **Completed**" if has_supported else "⚪ **Completed (unsupported only)**")
    header = [
        "### Latent0 Benchmark Status",
        "",
        final_icon,
        "",
    ]
    if run_url:
        header.append(f"- **Workflow Run:** {run_url}")
    if upload_runs:
        header.append(f"- **Run Artifacts (`{runs_bucket}`):** [{run_prefix}]({bucket_url})")
    else:
        header.append(f"- **Local Artifacts & VM Logs:** `{artifacts_dir}` *(not uploaded; pass `--upload-runs` to push to `{runs_bucket}`)*")
    header.extend([
        "",
        "| Label | Model | Status | Details |",
        "|---|---|---|---|",
        *rows,
    ])
    if collected_summaries:
        header.extend(["", "### Detailed Metrics", "", render_comparison_table(collected_summaries)])
    return any_failed, "\n".join(header)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or execute Latent0 cloud benchmarks on ephemeral GCP VMs.")
    ap.add_argument("--label", default="", help="Comma-separated benchmark label(s), e.g. bench:smollm2-135m-3w")
    ap.add_argument("--strict-prefix", action="store_true", help="Ignore labels without 'bench:' prefix (for PR events)")
    ap.add_argument("--workers", default="", help="Optional integer override for worker count (1..128)")
    ap.add_argument("--worker-profile", default="", help="Optional worker profile override (e.g. low-mem-2g, low-mem-piece)")
    ap.add_argument("--plan-only", action="store_true", help="Print plan JSON and exit without touching cloud")
    ap.add_argument("--plan-json", default="", help="Pre-computed plan JSON string (skip re-planning)")
    ap.add_argument("--dry-run", action="store_true", help="Render dry-run summary without creating VMs")
    ap.add_argument("--decoupled-verifier", action="store_true", help="Run latent0-api as a stateless HTTP gateway calling a standalone multi-model verifier over TCP (LATENT0_VERIFIER_ADDR)")
    ap.add_argument("--draft-model", default="", help="Optional local plaintext draft HF model for speculative decoding on the verifier (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--draft-k", type=int, default=0, help="Optional speculative decoding draft width k (1..16)")
    ap.add_argument("--dist-fv", action="store_true", help="Opt-in Stage 2 distributed Shamir Freivalds preprocessing (LATENT0_DIST_FV=1, zero verifier shard download)")
    ap.add_argument("--q4", action="store_true", help="Run native packed INT4 (q4_g32, #unfused-q4) kernel mode")
    ap.add_argument("--sparse-moe", action="store_true", help="Opt-in routing-disclosed sparse MoE execution (LATENT0_SPARSE_MOE=1)")
    ap.add_argument("--sparse-moe-dense-prefix", type=int, default=0, help="Optional number of leading MoE layers kept dense in sparse MoE mode")
    ap.add_argument("--tests", default="", help="Optional comma-separated override of test IDs (e.g. text-short-next-token,text-decode-32)")
    ap.add_argument("--bench-machine-type", default="e2-standard-4", help="Machine type for ephemeral bench control-plane VM (e.g. c3-standard-4 for deterministic Sapphire Rapids)")
    ap.add_argument("--wan-rtt-ms", type=int, default=0, help="Optional real WAN RTT (ms) applied via tc netem strictly to worker <-> client traffic (e.g. 10, 20, 40)")
    ap.add_argument("--wan-rtt-ms-list", default="", help="Per-worker WAN RTT (ms), comma list: worker i gets entry i, the last repeats (e.g. 0,150 = one near worker, the rest 150 ms away)")
    ap.add_argument("--upload-runs", action="store_true", help="Upload run artifacts & VM logs to --runs-bucket (off by default for local runs)")
    ap.add_argument("--tarball", default="", help="Path to pre-built latent0-<sha>.tar.gz (default: stage local binaries)")
    ap.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "latent0"))
    ap.add_argument("--zone", default=os.environ.get("GCP_ZONE", "europe-west1-b"))
    ap.add_argument("--registry-bucket", default=os.environ.get("LATENT0_REGISTRY_BUCKET", "gs://registry.latent0.com"))
    ap.add_argument("--cdn-url", default=os.environ.get("LATENT0_CDN_URL", "https://registry.latent0.com"))
    ap.add_argument("--runs-bucket", default=os.environ.get("LATENT0_RUNS_BUCKET", "gs://runs.latent0.com"))
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"))
    ap.add_argument("--run-prefix", default="")
    ap.add_argument("--artifacts-dir", default="bench-artifacts")
    ap.add_argument("--summary-out", default="", help="Write markdown summary to this path (e.g. $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--run-url", default=os.environ.get("RUN_URL", ""))
    ap.add_argument("--compare", nargs="+", default=[], help="Render side-by-side comparison table from summary JSON files")
    args = ap.parse_args()

    if args.compare:
        loaded = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in args.compare]
        print(render_comparison_table(loaded))
        return

    workers_override = None
    if args.workers.strip():
        if not args.workers.strip().isdigit() or not (1 <= int(args.workers.strip()) <= 128):
            raise SystemExit(f"Invalid --workers '{args.workers}': must be an integer between 1 and 128")
        workers_override = int(args.workers.strip())

    if args.plan_json.strip():
        plan = json.loads(args.plan_json)
    else:
        if not args.label.strip():
            raise SystemExit("Provide --label (e.g. --label bench:smollm2-135m-3w) or --plan-json.")
        plan = build_plan(
            args.label,
            strict_prefix=args.strict_prefix,
            workers_override=workers_override,
            profile_override=args.worker_profile.strip() or None,
        )

    if args.q4:
        for item in plan:
            if item.get("status") == "queued":
                item["kernel_mode"] = "unfused-q4"

    if args.tests.strip():
        override_tests = [t.strip() for t in args.tests.split(",") if t.strip()]
        for item in plan:
            if item.get("status") == "queued":
                item["test_ids"] = override_tests

    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return

    tarball = args.tarball.strip() or None
    if tarball and "*" in tarball:
        matches = sorted(glob.glob(tarball))
        if not matches:
            raise SystemExit(f"No tarball matched pattern: {tarball}")
        tarball = matches[0]

    run_prefix = args.run_prefix.strip() or f"local-run-{args.run_id}"
    any_failed, summary = execute_plan(
        plan,
        project=args.project,
        zone=args.zone,
        run_id=args.run_id,
        run_prefix=run_prefix,
        registry_bucket=args.registry_bucket,
        cdn_url=args.cdn_url,
        runs_bucket=args.runs_bucket,
        tarball=tarball,
        artifacts_dir=pathlib.Path(args.artifacts_dir),
        dry_run=args.dry_run,
        upload_runs=args.upload_runs,
        run_url=args.run_url or None,
        decoupled_verifier=args.decoupled_verifier,
        draft_model=args.draft_model.strip() or None,
        draft_k=(args.draft_k if args.draft_k > 0 else None),
        dist_fv=args.dist_fv,
        q4=args.q4,
        sparse_moe=args.sparse_moe,
        sparse_moe_dense_prefix=args.sparse_moe_dense_prefix,
        bench_machine_type=args.bench_machine_type.strip() or "e2-standard-4",
        wan_rtt_ms=max(0, args.wan_rtt_ms),
        wan_rtt_list=[max(0, int(x)) for x in args.wan_rtt_ms_list.split(",") if x.strip()] or None,
    )
    print(summary)
    if args.summary_out:
        with open(args.summary_out, "a", encoding="utf-8") as sf:
            sf.write(summary + "\n")
    if any_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
