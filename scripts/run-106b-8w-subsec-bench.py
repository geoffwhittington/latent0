#!/usr/bin/env python3
"""106B Sparse MoE (`zai-org/GLM-4.5-Air#unfused-q4`) 8 Ordinary Small-Cache Machines Sub-1s/tok Benchmark.

Tests the complete milestone end-to-end on 8 separate ordinary 32 GiB CPU machines with small local
caches (`24 GiB` strict disk cache cap, `24 GiB` RAM budget — well below half of the 57.72 GiB model):
  - Shamir `t = 2, n = 4` (`LATENT0_API_SHARES=4`) across 4 independent operators (full 2-party
    collusion resistance + active-set straggler hedging drops the slowest 1 of 4 parties!)
  - Multi-piece pipeline sharding (`LATENT0_API_PIECES=2`): each machine holds only 1/2 of 106B
    (`~2.88 GB` cold backbone download, `~14-16 GiB` active working set -> 100% RAM-resident!)
  - Lazy MoE worker streaming + compact single-copy `.p4x32` cache (strictly bounded by `DiskReservation`)
  - Client-side verified `q4_g32` `Q4LocalHead` (`-1` full WAN round & `-3.5 MB/tok` wire)
  - Client-side native `GLM-4.5-Air` built-in MTP Layer 46 speculative drafter (`.l0mtp`, zero-copy mmap)

Modes:
  - `--mode lan`:        8x `c3-standard-8` in `europe-west1-b` (0.2 ms LAN)
  - `--mode hetero-wan`: 4 real European regions (2 VMs/region = 4 independent regional operators):
      Party 0: 2x `europe-west1-b` (Belgium, ~0.2 ms, `c3-standard-8`)
      Party 1: 2x `europe-west4-a` (Netherlands, ~7.5 ms WAN, `c3-standard-8`)
      Party 2: 2x `europe-west3-a` (Frankfurt, ~10-12 ms WAN, `n2-standard-8`)
      Party 3: 2x `europe-north1-a` (Finland, ~31 ms WAN straggler dropped by t=2/n=4, `n2-standard-8`)

Guaranteed cross-zone VM teardown in `finally:` + 60-min systemd-run dead-man switch on every VM.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import dataclasses
import json
import os
import pathlib
import re
import subprocess
import tarfile
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@dataclasses.dataclass(frozen=True)
class WorkerSpec:
    idx: int
    party_group: str
    zone: str
    machine_type: str
    disk_type: str
    disk_gb: int
    mem_mib: int
    cache_mib: int
    hourly_usd: float


def build_fleet(mode: str, mem_mib: int, cache_mib: int) -> list[WorkerSpec]:
    if mode == "lan":
        specs = []
        for p in range(4):
            for piece in range(2):
                idx = p * 2 + piece + 1
                specs.append(
                    WorkerSpec(
                        idx=idx,
                        party_group=f"op-lan-{p}",
                        zone="europe-west1-b",
                        machine_type="c3-standard-8",
                        disk_type="pd-balanced",
                        disk_gb=60,
                        mem_mib=mem_mib,
                        cache_mib=cache_mib,
                        hourly_usd=0.4176,
                    )
                )
        return specs
    if mode == "hetero-wan":
        regions = [
            ("op-west1-be", "europe-west1-b", "c3-standard-8", "pd-balanced", 0.4176),
            ("op-west4-nl", "europe-west4-a", "c3-standard-8", "pd-balanced", 0.4176),
            ("op-west3-de", "europe-west3-a", "n2-standard-8", "pd-balanced", 0.4270),
            ("op-north1-fi", "europe-north1-a", "n2-standard-8", "pd-balanced", 0.4270),
        ]
        specs = []
        idx = 1
        for op, zone, mtype, dtype, usd in regions:
            for _piece in range(2):
                specs.append(
                    WorkerSpec(
                        idx=idx,
                        party_group=op,
                        zone=zone,
                        machine_type=mtype,
                        disk_type=dtype,
                        disk_gb=60,
                        mem_mib=mem_mib,
                        cache_mib=cache_mib,
                        hourly_usd=usd,
                    )
                )
                idx += 1
        return specs
    raise ValueError(f"Unknown mode: {mode}")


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
        raise RuntimeError(f"SSH failed on {vm} ({zone}, rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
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
    raise RuntimeError(f"Timed out waiting for SSH on {vm} ({zone})")


def probe_worker_hw(vm: str, spec: WorkerSpec, project: str, bench_ip: str) -> dict:
    cmd = (
        f"python3 -c '"
        f"import json, subprocess, re; "
        f"lscpu = subprocess.run([\"lscpu\"], capture_output=True, text=True).stdout; "
        f"model = next((l.split(\":\",1)[1].strip() for l in lscpu.splitlines() if \"Model name\" in l), \"unknown\"); "
        f"flags = next((l.split(\":\",1)[1].strip() for l in lscpu.splitlines() if l.startswith(\"Flags:\")), \"\"); "
        f"isa = [f for f in (\"avx512_vnni\", \"avx512f\", \"avx2\", \"fma\") if f in flags.split()]; "
        f"mem = subprocess.run([\"free\", \"-m\"], capture_output=True, text=True).stdout.splitlines()[1].split()[1]; "
        f"ping_out = subprocess.run([\"ping\", \"-c\", \"6\", \"-i\", \"0.2\", \"{bench_ip}\"], capture_output=True, text=True).stdout; "
        f"m = re.search(r\"min/avg/max/mdev = ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)\", ping_out); "
        f"rtt = {{\"min_ms\": float(m.group(1)), \"avg_ms\": float(m.group(2)), \"max_ms\": float(m.group(3)), \"mdev_ms\": float(m.group(4))}} if m else {{\"raw\": ping_out[-200:]}}; "
        f"print(json.dumps({{\"cpu_model\": model, \"isa\": isa, \"ram_mib\": int(mem), \"rtt\": rtt}}))'"
    )
    info = json.loads(ssh(vm, project, spec.zone, cmd).strip())
    info.update({
        "vm": vm,
        "party_group": spec.party_group,
        "zone": spec.zone,
        "machine_type": spec.machine_type,
        "mem_mib": spec.mem_mib,
        "cache_mib": spec.cache_mib,
    })
    return info


def create_operator_profiles(bench_vm: str, project: str, zone: str, groups: list[str]) -> dict[str, str]:
    """Create 1 distinct contributor account per regional operator on the control plane."""
    profiles: dict[str, str] = {}
    for g in sorted(set(groups)):
        b64 = ssh(
            bench_vm, project, zone,
            f"sudo bash -c 'D=/tmp/op-xdg-{g}; rm -rf \"$D\"; mkdir -p \"$D\"; "
            f"XDG_CONFIG_HOME=\"$D\" /opt/latent0/current/bin/latent0 signup --api-url http://127.0.0.1:8788 >/dev/null; "
            f"base64 -w0 \"$D/latent0/account.json\"'",
        ).strip()
        profiles[g] = b64
    return profiles


def start_workers(
    worker_vms: list[tuple[str, WorkerSpec]],
    project: str,
    *,
    bench_ip: str,
    coord_pub: str,
    profiles: dict[str, str],
) -> None:
    def _one(pair: tuple[str, WorkerSpec]) -> str:
        w, spec = pair
        prof = profiles[spec.party_group]
        return ssh(
            w, project, spec.zone,
            f"BENCH_INTERNAL_IP='{bench_ip}' COORD_PUB='{coord_pub}' REQUIRE_MTLS_TUNNEL=1 "
            f"WORKER_THREADS=8 WORKER_MEM_MIB={spec.mem_mib} WORKER_CACHE_MIB={spec.cache_mib} WORKER_SESSIONS=1 "
            f"WORKER_PROFILE_B64='{prof}' LATENT0_OPERATOR='{spec.party_group}' "
            f"LATENT0_EVICT_POLICY='tinylfu' LATENT0_CDN_CONCURRENCY=16 "
            f"LATENT0_PACKED_CACHE=1 LATENT0_LOAD_CONCURRENCY=4 LATENT0_PREFETCH_EXPERTS=1 "
            f"bash /tmp/bench-worker-start.sh",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_vms)) as pool:
        for (w, spec), out in zip(worker_vms, pool.map(_one, worker_vms)):
            last = out.strip().splitlines()[-1] if out.strip() else "ok"
            print(f"  [{w} @ {spec.zone} ({spec.party_group})] {spec.machine_type} mem={spec.mem_mib}MiB cache={spec.cache_mib}MiB -> {last}")


def wait_workers_online(bench_vm: str, project: str, zone: str, expect: int, timeout_s: int = 90) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        out = ssh(
            bench_vm, project, zone,
            "sudo bash -c 'TOK=$(cat /opt/latent0/coordinator-master.token); "
            "curl -fsS -H \"Authorization: Bearer $TOK\" http://127.0.0.1:8787/v1/workers 2>/dev/null || echo \"[]\"'",
            check=False,
        ).strip()
        try:
            data = json.loads(out)
            n = len(data) if isinstance(data, list) else len(data.get("workers", []))
            if n >= expect:
                print(f"  Coordinator confirms {n}/{expect} workers online and healthy.")
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for {expect} workers to register on coordinator")


def restart_api(
    bench_vm: str,
    project: str,
    zone: str,
    *,
    log_suffix: str,
    shares: int,
    pieces: int,
    slices: int = 1,
    draft_model: str,
    draft_k: int | None = None,
    auto_mtp: int = 1,
    client_lm_head: int = 1,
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
        f"  LATENT0_API_SHARES='{shares}' \\",
        f"  LATENT0_API_PIECES='{pieces}' \\",
        f"  LATENT0_API_SLICES='{slices}' \\",
        "  LATENT0_API_MAX_CELL_BYTES='100000000000' \\",
        "  LATENT0_SIGNUP_GRANT_CREDITS='1000000' \\",
        "  LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 \\",
        "  LATENT0_PREFIX_CACHE_MB='0' \\",
        "  LATENT0_LEASE_MS='90000' LATENT0_LEASE_STRIKES='3' LATENT0_SS_HEDGE_MS='500' \\",
        "  LATENT0_FV_POOL=6 LATENT0_FV_POOL_LOW=1 \\",
        f"  LATENT0_CLIENT_LM_HEAD='{client_lm_head}' \\",
        f"  LATENT0_AUTO_MTP='{auto_mtp}' \\",
    ]
    if draft_model:
        lines.append(f"  LATENT0_DRAFT_MODEL='{draft_model}' \\")
    if draft_k is not None:
        lines.append(f"  LATENT0_DRAFT_K='{draft_k}' \\")
    lines += [
        f"  /opt/latent0/current/bin/latent0-api --bind 127.0.0.1:8788 </dev/null >/opt/latent0/logs/api-{log_suffix}.log 2>&1 &",
        "for _ in $(seq 90); do curl -fsS http://127.0.0.1:8788/health >/dev/null 2>&1 && break; sleep 1; done",
        "curl -fsS http://127.0.0.1:8788/health >/dev/null",
    ]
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


def collect_worker_metrics(
    worker_vms: list[tuple[str, WorkerSpec]],
    project: str,
    out_dir: pathlib.Path,
    tag: str,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_list = []

    def _one(pair: tuple[str, WorkerSpec]) -> dict:
        w, spec = pair
        raw = ssh(
            w, project, spec.zone,
            "python3 - <<'PY'\n"
            "import json, pathlib, subprocess\n"
            "pids = subprocess.run(['pgrep', '-f', 'latent0 contribute'], capture_output=True, text=True).stdout.split()\n"
            "hwm = rss = anon = file_rss = 0\n"
            "for p in pids:\n"
            "    f = pathlib.Path(f'/proc/{p}/status')\n"
            "    if not f.is_file(): continue\n"
            "    for l in f.read_text().splitlines():\n"
            "        if l.startswith('VmHWM:'): hwm = max(hwm, int(l.split()[1]))\n"
            "        elif l.startswith('VmRSS:'): rss = max(rss, int(l.split()[1]))\n"
            "        elif l.startswith('RssAnon:'): anon = max(anon, int(l.split()[1]))\n"
            "        elif l.startswith('RssFile:'): file_rss = max(file_rss, int(l.split()[1]))\n"
            "cache_bytes = p4_cnt = raw_cnt = 0\n"
            "for root in (pathlib.Path('/tmp/l0-worker-xdg'), pathlib.Path.home().joinpath('.local/share/latent0')):\n"
            "    if not root.is_dir(): continue\n"
            "    for fp in root.rglob('*'):\n"
            "        if not fp.is_file(): continue\n"
            "        if fp.parent.name == 'packed' and fp.name.endswith('.p4x32'):\n"
            "            p4_cnt += 1; cache_bytes += fp.stat().st_size\n"
            "        elif fp.parent.name == 'sha256':\n"
            "            raw_cnt += 1; cache_bytes += fp.stat().st_size\n"
            "print(json.dumps({'peak_ram_mib': round(hwm/1024, 1), 'rss_mib': round(rss/1024, 1), 'rss_anon_mib': round(anon/1024, 1), 'rss_file_mib': round(file_rss/1024, 1), 'cache_gib': round(cache_bytes/(1<<30), 3), 'p4x32_files': p4_cnt, 'raw_files': raw_cnt}))\n"
            "PY",
            check=False,
        ).strip()
        run([
            "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
            f"{w}:/tmp/worker.log", str(out_dir / f"{w}-{tag}.log"),
            f"--project={project}", f"--zone={spec.zone}",
        ], check=False)
        return {
            "vm": w,
            "party_group": spec.party_group,
            "zone": spec.zone,
            "machine_type": spec.machine_type,
            "cache_cap_mib": spec.cache_mib,
            "metrics": json.loads(raw) if raw.startswith("{") else raw,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_vms)) as pool:
        for item in pool.map(_one, worker_vms):
            res_list.append(item)
    return res_list


def run_regime(
    bench_vm: str,
    project: str,
    zone: str,
    *,
    regime_name: str,
    test_ids: str,
    min_workers: int,
    artifacts_dir: pathlib.Path,
) -> dict:
    remote_dir = f"/opt/latent0/run-artifacts/{regime_name}"
    cmd = (
        f"sudo mkdir -p {remote_dir} && sudo python3 /tmp/bench-run-scenario.py "
        f"--label bench:glm-4.5-air-8w --model-key glm-4.5-air "
        f"--hf-id zai-org/GLM-4.5-Air --kernel-mode unfused-q4 "
        f"--test-ids {test_ids} --min-workers {min_workers} "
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
    return json.loads((local_dir / "summary.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--artifacts-dir", required=True)
    ap.add_argument("--mode", choices=["lan", "hetero-wan"], default="hetero-wan")
    ap.add_argument("--project", default="latent0")
    ap.add_argument("--ctrl-zone", default="europe-west1-b")
    ap.add_argument("--mem-mib", type=int, default=24576)
    ap.add_argument("--cache-mib", type=int, default=24576)
    ap.add_argument("--pieces", type=int, default=1)
    ap.add_argument("--slices", type=int, default=2)
    ap.add_argument("--mtp-k", type=int, default=3, help="Fixed MTP draft k for controlled comparison (0 = adaptive)")
    args = ap.parse_args()

    tarball = pathlib.Path(args.tarball).resolve()
    artifacts_dir = pathlib.Path(args.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    fleet = build_fleet(args.mode, args.mem_mib, args.cache_mib)
    run_id = f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"
    env_fleet = {**os.environ, "GCP_PROJECT_ID": args.project, "GCP_ZONE": args.ctrl_zone}
    bench_vm = f"l0b-{run_id}"
    worker_vms = [(f"l0w-{run_id}-{s.idx}", s) for s in fleet]
    created_workers: list[tuple[str, str]] = []
    t_run_start = time.monotonic()
    ttl_epoch = int(time.time()) + 60 * 60

    with tempfile.TemporaryDirectory(prefix="l0-106b-8w-") as td:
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
        worker_startup = tmp / "worker-startup.sh"
        worker_startup.write_text("#!/usr/bin/env bash\nsystemd-run --on-active=60m /sbin/poweroff\n", encoding="utf-8")

        try:
            print(f"==> [{args.mode}] Provisioning control plane {bench_vm} (c3-standard-8 @ {args.ctrl_zone})...")
            run([
                "bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-up", bench_vm,
                "--machine-type", "c3-standard-8", "--boot-disk-size", "60",
                "--max-runtime-min", "60", "--zone", args.ctrl_zone,
            ], env=env_fleet)
            bench_ip = run([
                "gcloud", "compute", "instances", "describe", bench_vm,
                f"--project={args.project}", f"--zone={args.ctrl_zone}",
                "--format=value(networkInterfaces[0].networkIP)",
            ], capture=True).strip()
            wait_ssh(bench_vm, args.project, args.ctrl_zone)

            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                str(tarball), str(tunnel_key.with_suffix(".pub")), str(tls_crt), str(tls_key),
                str(REPO_ROOT / "deploy/bench-control-plane.sh"),
                str(REPO_ROOT / "deploy/bench-run-scenario.py"),
                str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                str(REPO_ROOT / "models.json"), str(REPO_ROOT / "tests.json"),
                f"{bench_vm}:/tmp/", f"--project={args.project}", f"--zone={args.ctrl_zone}",
            ])
            ctrl_out = ssh(
                bench_vm, args.project, args.ctrl_zone,
                f"sudo env TARBALL_PATH='/tmp/{tarball.name}' DIST_NAME='{dist_name}' "
                f"TUNNEL_PUBKEY_PATH='/tmp/bench_tunnel_key.pub' "
                f"LATENT0_REGISTRY_BUCKET='gs://registry.latent0.com' LATENT0_CDN_URL='https://registry.latent0.com' "
                f"LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 "
                f"LATENT0_API_SHARES=4 LATENT0_API_PIECES={args.pieces} LATENT0_API_SLICES={args.slices} "
                f"LATENT0_FV_POOL=6 LATENT0_FV_POOL_LOW=1 "
                f"bash /tmp/bench-control-plane.sh",
            )
            (artifacts_dir / "bootstrap-ctrl.log").write_text(ctrl_out, encoding="utf-8")
            m = re.search(r"COORD_PUB=([0-9a-f]{64})", ctrl_out)
            if not m:
                raise RuntimeError("COORD_PUB missing from bench-control-plane output")
            coord_pub = m.group(1)

            print(f"==> Creating 4 independent regional operator accounts on {bench_vm}...")
            profiles = create_operator_profiles(bench_vm, args.project, args.ctrl_zone, [s.party_group for s in fleet])

            print(f"==> Provisioning {len(worker_vms)} ordinary small-cache worker VMs in parallel...")
            def _create_worker(pair: tuple[str, WorkerSpec]) -> tuple[str, str]:
                w, spec = pair
                run([
                    "gcloud", "compute", "instances", "create", w,
                    f"--project={args.project}", f"--zone={spec.zone}",
                    f"--machine-type={spec.machine_type}",
                    "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud",
                    f"--boot-disk-size={spec.disk_gb}", f"--boot-disk-type={spec.disk_type}",
                    "--scopes=https://www.googleapis.com/auth/devstorage.read_only",
                    f"--labels=app=latent0,role=bench-worker,expires={ttl_epoch}",
                    f"--metadata-from-file=startup-script={worker_startup}",
                    "--quiet",
                ])
                wait_ssh(w, args.project, spec.zone)
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    str(cli_bin), str(tunnel_key), str(tls_crt), str(tls_key),
                    str(REPO_ROOT / "deploy/bench-worker-start.sh"),
                    str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                    f"{w}:/tmp/", f"--project={args.project}", f"--zone={spec.zone}",
                ])
                ssh(w, args.project, spec.zone, "chmod 755 /tmp/latent0 /tmp/bench-worker-start.sh && chmod 600 /tmp/bench_tunnel_key")
                return (w, spec.zone)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_vms)) as pool:
                futs = [pool.submit(_create_worker, p) for p in worker_vms]
                for fut in futs:
                    created_workers.append(fut.result())

            print("==> Probing real hardware & cross-region RTT inventory...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_vms)) as pool:
                hw_inv = list(pool.map(lambda p: probe_worker_hw(p[0], p[1], args.project, bench_ip), worker_vms))
            (artifacts_dir / "hardware-inventory.json").write_text(json.dumps(hw_inv, indent=2), encoding="utf-8")
            for h in hw_inv:
                print(f"  {h['vm']} ({h['party_group']} @ {h['zone']}): {h['machine_type']} | {h['cpu_model']} | RTT={h['rtt']}")

            print("==> Starting 8 small-cache lazy-MoE compact-.p4x32 workers...")
            start_workers(worker_vms, args.project, bench_ip=bench_ip, coord_pub=coord_pub, profiles=profiles)
            wait_workers_online(bench_vm, args.project, args.ctrl_zone, expect=len(worker_vms))

            all_regimes = []

            # Regime 1: Cold + Identical-State Warm baseline (k=0, NO draft, local i16 lm_head,
            # pieces=args.pieces, slices=args.slices, shares=4 t=2, LATENT0_PREFIX_CACHE_MB=0)
            print(f"\n=== REGIME 1A (COLD): 8-Machine Small-Cache (pieces={args.pieces}, slices={args.slices}, shares=4 t=2, local lm_head, k=0) ===")
            restart_api(
                bench_vm, args.project, args.ctrl_zone,
                log_suffix="r1-nospec", shares=4, pieces=args.pieces, slices=args.slices, draft_model="none", auto_mtp=0, client_lm_head=1,
            )
            r1_cold = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="r1-8w-nospec-cold", test_ids="text-decode-32",
                min_workers=len(worker_vms), artifacts_dir=artifacts_dir,
            )
            r1_cold_ram = collect_worker_metrics(worker_vms, args.project, artifacts_dir / "logs" / "workers", "r1-cold")
            all_regimes.append({"regime": "r1-8w-nospec-cold", "draft": None, "summary": r1_cold, "workers": r1_cold_ram})

            print("\n=== REGIME 1B (WARM STEADY-STATE, ZERO PREFIX CACHE): k=0 Baseline ===")
            r1_warm = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="r1-8w-nospec-warm", test_ids="text-decode-32",
                min_workers=len(worker_vms), artifacts_dir=artifacts_dir,
            )
            r1_warm_ram = collect_worker_metrics(worker_vms, args.project, artifacts_dir / "logs" / "workers", "r1-warm")
            all_regimes.append({"regime": "r1-8w-nospec-warm", "draft": None, "summary": r1_warm, "workers": r1_warm_ram})

            # Regime 2: Native GLM-4.5-Air MTP Layer 46 + local i16 lm_head (same 8 machines,
            # Pass 2A populates fresh FV_SPARE, Pass 2B measures identical-state warm decode)
            print(f"\n=== REGIME 2A (WARM WORKERS / COLD FV): Native GLM-4.5-Air MTP L46 (k={args.mtp_k or 'adaptive'}) ===")
            restart_api(
                bench_vm, args.project, args.ctrl_zone,
                log_suffix="r2-mtp", shares=4, pieces=args.pieces, slices=args.slices, draft_model="mtp",
                draft_k=(args.mtp_k if args.mtp_k > 0 else None), auto_mtp=1, client_lm_head=1,
            )
            r2_coldfv = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="r2-8w-mtp-coldfv", test_ids="text-decode-32",
                min_workers=len(worker_vms), artifacts_dir=artifacts_dir,
            )
            all_regimes.append({"regime": "r2-8w-mtp-coldfv", "draft": "mtp:L46", "summary": r2_coldfv, "workers": []})

            print(f"\n=== REGIME 2B (WARM STEADY-STATE, ZERO PREFIX CACHE): Native GLM-4.5-Air MTP L46 (k={args.mtp_k or 'adaptive'}) ===")
            r2_warm = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="r2-8w-mtp-warm", test_ids="text-decode-32",
                min_workers=len(worker_vms), artifacts_dir=artifacts_dir,
            )
            r2_warm_ram = collect_worker_metrics(worker_vms, args.project, artifacts_dir / "logs" / "workers", "r2-warm")
            all_regimes.append({"regime": "r2-8w-mtp-warm", "draft": "mtp:L46", "summary": r2_warm, "workers": r2_warm_ram})

            wall_s = time.monotonic() - t_run_start
            hourly = 0.4176 + sum(s.hourly_usd for s in fleet)
            cost_usd = hourly * (wall_s / 3600.0)
            out_summary = {
                "mode": args.mode,
                "model": "zai-org/GLM-4.5-Air#unfused-q4",
                "shares": 4,
                "threshold": 2,
                "pieces": args.pieces,
                "slices": args.slices,
                "workers": len(fleet),
                "mem_mib": args.mem_mib,
                "cache_mib": args.cache_mib,
                "tarball": tarball.name,
                "wall_total_s": round(wall_s, 1),
                "hourly_usd": round(hourly, 4),
                "est_cost_usd": round(cost_usd, 4),
                "hardware_inventory": hw_inv,
                "regimes": all_regimes,
            }
            (artifacts_dir / "bench-106b-8w-summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
            print(f"\n==> Completed 8-machine 106B benchmark in {wall_s:.1f}s (est ${cost_usd:.3f}).")

        finally:
            print("==> Collecting control-plane & worker logs before teardown...")
            ctrl_logs = artifacts_dir / "logs" / "ctrl"
            ctrl_logs.mkdir(parents=True, exist_ok=True)
            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
                f"{bench_vm}:/opt/latent0/logs/.", str(ctrl_logs),
                f"--project={args.project}", f"--zone={args.ctrl_zone}",
            ], check=False)
            if created_workers:
                collect_worker_metrics(
                    [(w, s) for w, s in worker_vms if any(cw == w for cw, _ in created_workers)],
                    args.project, artifacts_dir / "logs" / "workers", "final",
                )
            print("==> Deleting ALL ephemeral VMs across all zones...")
            to_del = [(bench_vm, args.ctrl_zone)] + list(created_workers)
            def _del(item: tuple[str, str]) -> None:
                vm, z = item
                subprocess.run(
                    ["gcloud", "compute", "instances", "delete", vm, f"--project={args.project}", f"--zone={z}", "--quiet"],
                    check=False,
                )
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_del)) as pool:
                list(pool.map(_del, to_del))


if __name__ == "__main__":
    main()
