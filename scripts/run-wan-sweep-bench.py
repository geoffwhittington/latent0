#!/usr/bin/env python3
"""Controlled LAN + Real WAN (10/20/40 ms RTT) Sweep Benchmark on Separate Ephemeral GCP VMs.

Reuses one ephemeral control-plane VM (c3-standard-4) + 3 separate worker VMs (c3-standard-8) so
the 17.5 GB Qwen3-30B-A3B q4_g32 shards are downloaded ONCE and the 20-set Freivalds pool is
built ONCE, then sweeps:
  - 0 ms (LAN): adaptive_k, fixed k=3 (width=4), and no-draft (k=0)
  - 10 ms WAN RTT: no-draft (k=0) vs live adaptive_k
  - 20 ms WAN RTT: no-draft (k=0) vs live adaptive_k
  - 40 ms WAN RTT: no-draft (k=0) vs live adaptive_k

Between each regime, restarts ONLY `latent0-api` (clearing `SPEC_TELEMETRY` EWMA so every RTT
regime calibrates cleanly from scratch while keeping worker RAM 100% resident and fvpool cached
on disk), and applies `tc netem` STRICTLY to `${BENCH_INTERNAL_IP}/32` on all 3 worker VMs
(verified with `ping`). Guaranteed VM teardown in `finally:`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(cmd: list[str], *, env: dict[str, str] | None = None, capture: bool = False, check: bool = True) -> str:
    if capture:
        return subprocess.check_output(cmd, env=env, text=True)
    subprocess.run(cmd, env=env, check=check)
    return ""


def ssh(vm: str, project: str, zone: str, command: str, *, check: bool = True) -> str:
    res = subprocess.run(
        [
            "gcloud", "compute", "ssh", vm, "--tunnel-through-iap", "--quiet",
            f"--project={project}", f"--zone={zone}", f"--command={command}",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"SSH failed on {vm} (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def wait_ssh(vm: str, project: str, zone: str, timeout_s: int = 240) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        res = subprocess.run(
            [
                "gcloud", "compute", "ssh", vm, "--tunnel-through-iap", "--quiet",
                f"--project={project}", f"--zone={zone}", "--command=true",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            return
        time.sleep(3)
    raise RuntimeError(f"Timed out waiting for SSH on {vm}")


def set_worker_rtt(workers: list[str], project: str, zone: str, bench_ip: str, rtt_ms: int) -> dict[str, str]:
    def _one(w: str) -> tuple[str, str]:
        if rtt_ms <= 0:
            cmd = (
                f"PRIMARY_NIC=$(ip route get {bench_ip} | awk '/dev/ {{for(i=1;i<=NF;i++) if($i==\"dev\"){{print $(i+1); exit}}}}'); "
                f"sudo tc qdisc del dev \"$PRIMARY_NIC\" root 2>/dev/null || true; "
                f"ping -c 4 -W 2 {bench_ip} | tail -n 2"
            )
        else:
            cmd = (
                f"PRIMARY_NIC=$(ip route get {bench_ip} | awk '/dev/ {{for(i=1;i<=NF;i++) if($i==\"dev\"){{print $(i+1); exit}}}}'); "
                f"sudo tc qdisc del dev \"$PRIMARY_NIC\" root 2>/dev/null || true; "
                f"sudo tc qdisc add dev \"$PRIMARY_NIC\" root handle 1: prio bands 3 priomap 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0; "
                f"sudo tc qdisc add dev \"$PRIMARY_NIC\" parent 1:3 handle 30: netem delay {rtt_ms}ms; "
                f"sudo tc filter add dev \"$PRIMARY_NIC\" protocol ip parent 1:0 prio 1 u32 match ip dst {bench_ip}/32 flowid 1:3; "
                f"ping -c 4 -W 2 {bench_ip} | tail -n 2"
            )
        return w, ssh(w, project, zone, cmd).strip()

    out: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
        for w, txt in pool.map(_one, workers):
            out[w] = txt
    return out


def restart_api(
    bench_vm: str,
    project: str,
    zone: str,
    *,
    draft_model: str | None,
    draft_k: int | None,
    log_suffix: str,
) -> None:
    lines = [
        "set -euo pipefail",
        "pkill -x latent0-api 2>/dev/null || true",
        "pkill -x latent0 2>/dev/null || true",
        "sleep 1",
        "MASTER_TOKEN=$(cat /opt/latent0/coordinator-master.token)",
        "TICKET_KEY=$(cat /opt/latent0/relay-ticket.key)",
        "cd /opt/latent0/current",
        "setsid env \\",
        "  DATABASE_URL='postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0' \\",
        "  REDIS_URL='redis://127.0.0.1:6379/' \\",
        "  LATENT0_COORDINATOR_URL='http://127.0.0.1:8787' \\",
        "  LATENT0_COORDINATOR_TOKEN=\"$MASTER_TOKEN\" \\",
        "  LATENT0_RELAY_TICKET_KEY=\"$TICKET_KEY\" \\",
        "  LATENT0_REGISTRY_DIR='/var/lib/latent0/registry' \\",
        "  LATENT0_CDN_URL='https://registry.latent0.com' \\",
        "  LATENT0_ALLOWED_STATUSES='stable,beta,alpha' \\",
        "  LATENT0_API_PREWARM='0' \\",
        "  LATENT0_SIGNUP_GRANT_CREDITS='1000000' \\",
        "  LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 \\",
        "  LATENT0_FV_POOL=20 LATENT0_FV_POOL_LOW=1 \\",
    ]
    if draft_model:
        lines.append(f"  LATENT0_DRAFT_MODEL='{draft_model}' \\")
    if draft_k is not None:
        lines.append(f"  LATENT0_DRAFT_K='{draft_k}' \\")
    lines.extend([
        f"  /opt/latent0/current/bin/latent0-api --bind 127.0.0.1:8788 </dev/null >/opt/latent0/logs/api-{log_suffix}.log 2>&1 &",
        "for _ in $(seq 60); do curl -fsS http://127.0.0.1:8788/health >/dev/null 2>&1 && break; sleep 1; done",
        "curl -fsS http://127.0.0.1:8788/health >/dev/null",
    ])
    script = "\n".join(lines) + "\n"
    res = subprocess.run(
        [
            "gcloud", "compute", "ssh", bench_vm, "--tunnel-through-iap", "--quiet",
            f"--project={project}", f"--zone={zone}", "--command=sudo bash -s",
        ],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"restart_api failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def run_regime(
    bench_vm: str,
    project: str,
    zone: str,
    *,
    regime_name: str,
    test_ids: str,
    artifacts_dir: pathlib.Path,
) -> dict:
    remote_dir = f"/opt/latent0/run-artifacts/{regime_name}"
    cmd = (
        f"sudo mkdir -p {remote_dir} && sudo python3 /tmp/bench-run-scenario.py "
        f"--label bench:qwen3-30b-a3b-9w --model-key qwen3-30b-a3b "
        f"--hf-id Qwen/Qwen3-30B-A3B --kernel-mode unfused-q4 "
        f"--test-ids {test_ids} --min-workers 3 "
        f"--cdn-url https://registry.latent0.com --registry-bucket gs://registry.latent0.com "
        f"--out-dir {remote_dir}"
    )
    out = ssh(bench_vm, project, zone, cmd)
    local_dir = artifacts_dir / regime_name
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "bench-run.log").write_text(out, encoding="utf-8")
    run([
        "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
        f"{bench_vm}:{remote_dir}/.", str(local_dir),
        f"--project={project}", f"--zone={zone}",
    ])
    summary = json.loads((local_dir / "summary.json").read_text(encoding="utf-8"))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--artifacts-dir", required=True)
    ap.add_argument("--project", default="latent0")
    ap.add_argument("--zone", default="europe-west1-b")
    ap.add_argument("--rtts", default="0,10,20,40", help="Comma-separated RTTs in ms to sweep")
    args = ap.parse_args()

    tarball = pathlib.Path(args.tarball).resolve()
    artifacts_dir = pathlib.Path(args.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    rtts = [int(x.strip()) for x in args.rtts.split(",") if x.strip()]

    run_id = f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"
    env_fleet = {**os.environ, "GCP_PROJECT_ID": args.project, "GCP_ZONE": args.zone}
    bench_vm = f"l0b-{run_id}"
    workers: list[str] = []
    t_run_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="l0-wan-") as td:
        tmp = pathlib.Path(td)
        with tarfile.open(tarball, "r:gz") as tf:
            top_dirs = {m.name.split("/")[0] for m in tf.getmembers() if m.name}
            dist_name = sorted(top_dirs)[0]
            tf.extractall(tmp)
        cli_bin = tmp / dist_name / "bin" / "latent0"

        tunnel_key = tmp / "bench_tunnel_key"
        run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(tunnel_key), "-q"])
        tls_crt = tmp / "bench_tls.crt"
        tls_key = tmp / "bench_tls.key"
        run([
            "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
            "-keyout", str(tls_key), "-out", str(tls_crt),
            "-days", "1", "-nodes", "-subj", "/CN=latent0-bench-tunnel",
        ])

        try:
            print(f"==> Provisioning control plane VM {bench_vm} (c3-standard-4)...")
            run([
                "bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-up", bench_vm,
                "--machine-type", "c3-standard-4", "--boot-disk-size", "60",
                "--max-runtime-min", "75", "--zone", args.zone,
            ], env=env_fleet)
            bench_ip = run([
                "gcloud", "compute", "instances", "describe", bench_vm,
                f"--project={args.project}", f"--zone={args.zone}",
                "--format=value(networkInterfaces[0].networkIP)",
            ], capture=True).strip()
            wait_ssh(bench_vm, args.project, args.zone)

            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                str(tarball), str(tunnel_key.with_suffix(".pub")), str(tls_crt), str(tls_key),
                str(REPO_ROOT / "deploy/bench-control-plane.sh"),
                str(REPO_ROOT / "deploy/bench-run-scenario.py"),
                str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                str(REPO_ROOT / "models.json"), str(REPO_ROOT / "tests.json"),
                f"{bench_vm}:/tmp/", f"--project={args.project}", f"--zone={args.zone}",
            ])
            ctrl_out = ssh(
                bench_vm, args.project, args.zone,
                f"sudo env TARBALL_PATH='/tmp/{tarball.name}' DIST_NAME='{dist_name}' "
                f"TUNNEL_PUBKEY_PATH='/tmp/bench_tunnel_key.pub' "
                f"LATENT0_REGISTRY_BUCKET='gs://registry.latent0.com' LATENT0_CDN_URL='https://registry.latent0.com' "
                f"LATENT0_DRAFT_MODEL='Qwen/Qwen3-0.6B' LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 "
                f"LATENT0_SPARSE_MOE=1 LATENT0_FV_POOL=20 LATENT0_FV_POOL_LOW=1 "
                f"bash /tmp/bench-control-plane.sh",
            )
            (artifacts_dir / "bootstrap-ctrl.log").write_text(ctrl_out, encoding="utf-8")
            m = re.search(r"COORD_PUB=([0-9a-f]{64})", ctrl_out)
            if not m:
                raise RuntimeError("COORD_PUB missing from bench-control-plane output")
            coord_pub = m.group(1)
            print(f"==> Control plane ready at {bench_ip} (COORD_PUB={coord_pub[:16]}...)")

            # Provision 3 separate c3-standard-8 workers via fleet.sh up
            print("==> Provisioning 3 separate c3-standard-8 worker VMs (profile=cpu-8t-32g)...")
            up_out = run([
                "bash", str(REPO_ROOT / "scripts/fleet.sh"), "up",
                "cpu-8t-32g", "3",
                "--budget-usd", "3.0", "--max-runtime-min", "75",
                "--zone", args.zone, "--run-id", run_id,
            ], env=env_fleet, capture=True)
            print(up_out.strip())
            m_prov = re.search(r"^Provisioned:\s+(.+)$", up_out, re.MULTILINE)
            if not m_prov:
                raise RuntimeError(f"Could not parse provisioned workers from fleet.sh up:\n{up_out}")
            # `fleet.sh up` prints `Provisioned: name:zone:profile ...` — strip `:zone:profile`!
            workers = [w.strip().split(":")[0] for w in m_prov.group(1).split() if w.strip()]

            def _boot_worker(w: str) -> str:
                wait_ssh(w, args.project, args.zone)
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    str(cli_bin), str(tunnel_key), str(tls_crt), str(tls_key),
                    str(REPO_ROOT / "deploy/bench-worker-start.sh"),
                    str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                    f"{w}:/tmp/", f"--project={args.project}", f"--zone={args.zone}",
                ])
                return ssh(
                    w, args.project, args.zone,
                    f"BENCH_INTERNAL_IP='{bench_ip}' COORD_PUB='{coord_pub}' "
                    f"WORKER_THREADS=8 WORKER_MEM_MIB=26624 WORKER_CACHE_MIB=65536 WORKER_SESSIONS=1 "
                    f"bash /tmp/bench-worker-start.sh",
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for w, out in zip(workers, pool.map(_boot_worker, workers)):
                    print(out.strip().splitlines()[-1])

            all_results: list[dict] = []
            cold_done = False

            for rtt in rtts:
                print(f"\n==================== RTT = {rtt} ms ====================")
                pings = set_worker_rtt(workers, args.project, args.zone, bench_ip, rtt)
                for w, p in pings.items():
                    print(f"  [ping {w}] {p.splitlines()[-1] if p else 'n/a'}")

                # 1. Adaptive speculative decoding (`Qwen/Qwen3-0.6B`)
                # Every regime runs identical `text-decode-4,text-decode-32` so BOTH `adapt`, `k3`,
                # and `nospec` evaluate `text-decode-32` with 100% identical warm prefix-cache state!
                if cold_done:
                    restart_api(bench_vm, args.project, args.zone, draft_model="Qwen/Qwen3-0.6B", draft_k=None, log_suffix=f"rtt{rtt}-adapt")
                tests_adapt = "text-short-next-token,text-decode-4,text-decode-32" if not cold_done else "text-decode-4,text-decode-32"
                cold_done = True
                reg_adapt = f"rtt{rtt}ms-adapt"
                print(f"==> Running {reg_adapt} ({tests_adapt})...")
                s_adapt = run_regime(bench_vm, args.project, args.zone, regime_name=reg_adapt, test_ids=tests_adapt, artifacts_dir=artifacts_dir)
                all_results.append({"rtt_ms": rtt, "mode": "adaptive_spec", "regime": reg_adapt, "pings": pings, "summary": s_adapt})

                # On LAN (0 ms), also measure fixed k=3 (width=4 hitting 4-token VNNI kernel!)
                if rtt == 0:
                    restart_api(bench_vm, args.project, args.zone, draft_model="Qwen/Qwen3-0.6B", draft_k=3, log_suffix="rtt0-k3")
                    print("==> Running rtt0ms-k3-w4 (text-decode-4,text-decode-32, fixed k=3 / width=4)...")
                    s_k3 = run_regime(bench_vm, args.project, args.zone, regime_name="rtt0ms-k3-w4", test_ids="text-decode-4,text-decode-32", artifacts_dir=artifacts_dir)
                    all_results.append({"rtt_ms": 0, "mode": "fixed_k3_w4", "regime": "rtt0ms-k3-w4", "pings": pings, "summary": s_k3})

                # 2. No-draft baseline (`k=0`, 193 rounds/tok) at this exact RTT with identical prefix-cache state
                restart_api(bench_vm, args.project, args.zone, draft_model=None, draft_k=None, log_suffix=f"rtt{rtt}-nospec")
                reg_no = f"rtt{rtt}ms-nospec"
                print(f"==> Running {reg_no} (text-decode-4,text-decode-32, no draft k=0)...")
                s_no = run_regime(bench_vm, args.project, args.zone, regime_name=reg_no, test_ids="text-decode-4,text-decode-32", artifacts_dir=artifacts_dir)
                all_results.append({"rtt_ms": rtt, "mode": "no_draft_k0", "regime": reg_no, "pings": pings, "summary": s_no})

            # Collect logs & peak RAM from workers and control plane
            logs_dir = artifacts_dir / "logs"
            (logs_dir / "ctrl").mkdir(parents=True, exist_ok=True)
            (logs_dir / "workers").mkdir(parents=True, exist_ok=True)
            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
                f"{bench_vm}:/opt/latent0/logs/.", str(logs_dir / "ctrl"),
                f"--project={args.project}", f"--zone={args.zone}",
            ], check=False)
            worker_ram = []
            for w in workers:
                ram_json = ssh(
                    w, args.project, args.zone,
                    "python3 -c 'import json,pathlib,subprocess; "
                    "pids=subprocess.run([\"pgrep\",\"-f\",\"latent0 contribute\"],capture_output=True,text=True).stdout.split(); "
                    "hwm=rss=0; "
                    "[((hwm:=max(hwm,int(l.split()[1]))) if l.startswith(\"VmHWM:\") else (rss:=max(rss,int(l.split()[1]))) if l.startswith(\"VmRSS:\") else None) "
                    "for p in pids if pathlib.Path(f\"/proc/{p}/status\").is_file() for l in pathlib.Path(f\"/proc/{p}/status\").read_text().splitlines()]; "
                    "print(json.dumps({\"peak_ram_mib\":round(hwm/1024,1),\"rss_mib\":round(rss/1024,1)}))'",
                    check=False,
                ).strip()
                worker_ram.append({"vm": w, "metrics": ram_json})
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    f"{w}:/tmp/worker.log", str(logs_dir / "workers" / f"{w}.log"),
                    f"--project={args.project}", f"--zone={args.zone}",
                ], check=False)

            wall_total_s = time.monotonic() - t_run_start
            # Cost estimate: 1x c3-standard-4 ($0.2088/hr) + 3x c3-standard-8 ($0.4176/hr each) = $1.4616/hr
            cost_usd = (wall_total_s / 3600.0) * (0.2088 + 3 * 0.4176)
            report = {
                "tarball": tarball.name,
                "wall_total_s": round(wall_total_s, 1),
                "est_cost_usd": round(cost_usd, 4),
                "worker_ram": worker_ram,
                "regimes": all_results,
            }
            (artifacts_dir / "wan-sweep-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\n==> WAN Sweep Complete in {wall_total_s:.1f}s (est cost ${cost_usd:.4f})!")
            print(f"{'Regime':<18} {'RTT':>5} {'Mode':<14} {'Width':>5} {'Rounds/t':>8} {'MB/tok':>7} {'Decode tok/s':>12} {'ms/tok':>8} {'TTFT ms':>9} {'Hit%':>6} {'VerifFail':>9}")
            for item in all_results:
                reg = item["regime"]
                req_path = artifacts_dir / reg / "text-decode-32-req0.json"
                if not req_path.is_file():
                    continue
                d = json.loads(req_path.read_text(encoding="utf-8"))
                r = d["report"]
                st = r["stats"]
                dec = r["decode"]
                dec_s = sum(st["per_generated_token_wall_s"])
                tps = 32.0 / dec_s if dec_s > 0 else 0.0
                ms_t = dec_s * 1000.0 / 32.0
                ttft = st["prefill_wall_s"] * 1000.0
                ss = st["secret_sharing"]
                db = ss["decode_breakdown"]
                rounds_t = db["rounds"] / 32.0
                mb_t = (db.get("bytes_up", 0) + db.get("bytes_down", 0)) / (32.0 * 1e6)
                hit_pct = ss["verified"].get("avg_cache_hit_rate", 0.0) * 100.0
                vf = ss["mac_failures"] + ss["verified"]["receipts_rejected"]
                print(f"{reg:<18} {item['rtt_ms']:>4}m {item['mode']:<14} {dec['width']:>5} {rounds_t:>8.1f} {mb_t:>7.2f} {tps:>12.3f} {ms_t:>8.1f} {ttft:>9.1f} {hit_pct:>5.1f}% {vf:>9}")
        finally:
            print("==> Deleting all ephemeral worker & control-plane VMs...")
            if workers:
                subprocess.run(
                    ["gcloud", "compute", "instances", "delete", *workers, f"--project={args.project}", f"--zone={args.zone}", "--quiet"],
                    check=False,
                )
            subprocess.run(
                ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-down", bench_vm, "--zone", args.zone],
                env=env_fleet,
                check=False,
            )


if __name__ == "__main__":
    main()
