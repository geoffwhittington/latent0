#!/usr/bin/env python3
"""106B Sparse MoE (`zai-org/GLM-4.5-Air#unfused-q4`) Genuinely Heterogeneous Multi-Region Benchmark.

Tests Priorities A + B + C + D end to end on genuinely heterogeneous CPU hardware, RAM capacities,
disk tiers, and real cross-region European fiber (NO `tc netem` simulation):

  Control plane (`europe-west1-b`, Belgium):
    - `c3-standard-8` (8 vCPU Intel Sapphire Rapids AVX-512, 32 GiB RAM, 60 GB pd-balanced)
    - Runs coordinator + API + thin-client GLM-4.5-Air bundle + Q8 INT8 `jukofyork/GLM-4.5-DRAFT-0.6B-v3.0`

  3 separate heterogeneous worker VMs (180 GB boot disk each so raw + `.p4x32` fit cleanly):
    1. `europe-west1-b` (Belgium, ~0.3 ms RTT):
       `c3-standard-8`  (Intel Sapphire Rapids AVX-512 VNNI, 32 GiB RAM, 24 GiB tight budget, `pd-balanced`)
    2. `europe-west4-a` (Netherlands, real ~4-6 ms WAN):
       `n2d-highmem-8`  (AMD EPYC Milan/Rome AVX2, 64 GiB RAM, 61 GiB full budget, `pd-ssd`)
    3. `europe-west3-a` (Frankfurt, real ~10-14 ms WAN):
       `n2-standard-8`  (Intel Ice/Cascade Lake AVX-512/AVX2, 32 GiB RAM, 24 GiB tight budget, `pd-standard`)

Downloads the 57.72 GiB 1-expert-per-shard `q4_g32` model ONCE per worker, then runs 3 regimes:
  1. `hetero-nopack-nospec`: Baseline (`LATENT0_PACKED_CACHE=0`, serial load, no prefetch, k=0)
  2. `hetero-p4x32-nospec`:  Prepacked `.p4x32` + parallel `ensure_many` (4) + cross-layer prefetch (k=0)
  3. `hetero-p4x32-spec`:    Prepacked `.p4x32` + parallel prefetch + `jukofyork/GLM-4.5-DRAFT-0.6B-v3.0` (`adaptive_k`)

Guaranteed cross-zone VM teardown in `finally:` + 75-min systemd-run dead-man switch on every VM.
"""

from __future__ import annotations

import argparse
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
DRAFT_MODEL_ID = "jukofyork/GLM-4.5-DRAFT-0.6B-v3.0"


@dataclasses.dataclass(frozen=True)
class WorkerSpec:
    idx: int
    zone: str
    machine_type: str
    disk_type: str
    disk_gb: int
    mem_mib: int
    hourly_usd: float
    desc: str


DEFAULT_WORKERS = [
    WorkerSpec(1, "europe-west1-b", "c3-standard-8", "pd-balanced", 250, 24576, 0.4176, "Belgium / Intel Sapphire Rapids AVX-512 VNNI / 32G (24G tight) / 250G pd-balanced"),
    WorkerSpec(2, "europe-west4-a", "n2d-highmem-8", "pd-ssd", 300, 62464, 0.4540, "Netherlands / AMD EPYC AVX2 / 64G (61G full) / 300G pd-ssd"),
    WorkerSpec(3, "europe-north1-a", "n2-standard-8", "pd-balanced", 400, 24576, 0.4270, "Finland (~28ms WAN) / Intel Ice-Cascade Lake / 32G (24G tight) / 400G pd-balanced"),
]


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
        f"ping_out = subprocess.run([\"ping\", \"-c\", \"8\", \"-i\", \"0.2\", \"{bench_ip}\"], capture_output=True, text=True).stdout; "
        f"m = re.search(r\"min/avg/max/mdev = ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)\", ping_out); "
        f"rtt = {{\"min_ms\": float(m.group(1)), \"avg_ms\": float(m.group(2)), \"max_ms\": float(m.group(3)), \"mdev_ms\": float(m.group(4))}} if m else {{\"raw\": ping_out[-200:]}}; "
        f"subprocess.run([\"bash\", \"-c\", \"dd if=/dev/urandom of=/tmp/l0-disk-probe.bin bs=1M count=128 status=none && sync\"], check=True); "
        f"dd_rd = subprocess.run([\"bash\", \"-c\", \"dd if=/tmp/l0-disk-probe.bin of=/dev/null bs=1M iflag=direct 2>&1; rm -f /tmp/l0-disk-probe.bin\"], capture_output=True, text=True).stdout.strip().splitlines()[-1]; "
        f"print(json.dumps({{\"cpu_model\": model, \"isa\": isa, \"ram_mib\": int(mem), \"rtt\": rtt, \"disk_direct_read\": dd_rd}}))'"
    )
    raw = ssh(vm, project, spec.zone, cmd).strip()
    info = json.loads(raw)
    info.update({
        "vm": vm,
        "zone": spec.zone,
        "machine_type": spec.machine_type,
        "disk_type": spec.disk_type,
        "disk_gb": spec.disk_gb,
        "worker_mem_budget_mib": spec.mem_mib,
    })
    return info


def start_workers(
    worker_vms: list[tuple[str, WorkerSpec]],
    project: str,
    *,
    bench_ip: str,
    coord_pub: str,
    packed_cache: int,
    load_concurrency: int,
    prefetch_experts: int,
) -> None:
    def _one(pair: tuple[str, WorkerSpec]) -> str:
        w, spec = pair
        return ssh(
            w, project, spec.zone,
            f"BENCH_INTERNAL_IP='{bench_ip}' COORD_PUB='{coord_pub}' "
            f"WORKER_THREADS=8 WORKER_MEM_MIB={spec.mem_mib} WORKER_CACHE_MIB=143360 WORKER_SESSIONS=1 "
            f"LATENT0_EVICT_POLICY='tinylfu' LATENT0_CDN_CONCURRENCY=24 "
            f"LATENT0_PACKED_CACHE={packed_cache} LATENT0_LOAD_CONCURRENCY={load_concurrency} "
            f"LATENT0_PREFETCH_EXPERTS={prefetch_experts} "
            f"bash /tmp/bench-worker-start.sh",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_vms)) as pool:
        for (w, spec), out in zip(worker_vms, pool.map(_one, worker_vms)):
            last = out.strip().splitlines()[-1] if out.strip() else "ok"
            print(f"  [{w} @ {spec.zone}] {spec.machine_type} mem={spec.mem_mib}MiB packed={packed_cache} conc={load_concurrency} pf={prefetch_experts} -> {last}")


def wait_workers_online(bench_vm: str, project: str, zone: str, expect: int = 3, timeout_s: int = 90) -> None:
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
    draft_model: str = "",
) -> None:
    draft_line = f"  LATENT0_DRAFT_MODEL='{draft_model}' \\" if draft_model else ""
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
        "  LATENT0_API_PIECES='1' \\",
        "  LATENT0_API_MAX_CELL_BYTES='100000000000' \\",
        "  LATENT0_SIGNUP_GRANT_CREDITS='1000000' \\",
        "  LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 \\",
        "  LATENT0_FV_POOL=6 LATENT0_FV_POOL_LOW=1 \\",
    ]
    if draft_line:
        lines.append(draft_line)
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
    for w, spec in worker_vms:
        ram_json = ssh(
            w, project, spec.zone,
            "python3 -c 'import json,pathlib,subprocess; "
            "pids=subprocess.run([\"pgrep\",\"-f\",\"latent0 contribute\"],capture_output=True,text=True).stdout.split(); "
            "hwm=rss=anon=file_rss=0; "
            "for p in pids:\n"
            "  f=pathlib.Path(f\"/proc/{p}/status\")\n"
            "  if not f.is_file(): continue\n"
            "  for l in f.read_text().splitlines():\n"
            "    if l.startswith(\"VmHWM:\"): hwm=max(hwm,int(l.split()[1]))\n"
            "    elif l.startswith(\"VmRSS:\"): rss=max(rss,int(l.split()[1]))\n"
            "    elif l.startswith(\"RssAnon:\"): anon=max(anon,int(l.split()[1]))\n"
            "    elif l.startswith(\"RssFile:\"): file_rss=max(file_rss,int(l.split()[1]))\n"
            "p4_count=len(list(pathlib.Path(\"/tmp/l0-worker-xdg\").rglob(\"*.p4x32\"))) if pathlib.Path(\"/tmp/l0-worker-xdg\").is_dir() else 0; "
            "p4_home=len(list(pathlib.Path.home().joinpath(\".local/share/latent0\").rglob(\"*.p4x32\"))) if pathlib.Path.home().joinpath(\".local/share/latent0\").is_dir() else 0; "
            "print(json.dumps({\"peak_ram_mib\":round(hwm/1024,1),\"rss_mib\":round(rss/1024,1),\"rss_anon_mib\":round(anon/1024,1),\"rss_file_mib\":round(file_rss/1024,1),\"p4x32_files\":p4_count+p4_home}))'",
            check=False,
        ).strip()
        res_list.append({"vm": w, "zone": spec.zone, "machine_type": spec.machine_type, "disk_type": spec.disk_type, "metrics": ram_json})
        run([
            "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
            f"{w}:/tmp/worker.log", str(out_dir / f"{w}-{tag}.log"),
            f"--project={project}", f"--zone={spec.zone}",
        ], check=False)
    return res_list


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
        f"--label bench:hetero-glm-4.5-air-3w --model-key glm-4.5-air "
        f"--hf-id zai-org/GLM-4.5-Air --kernel-mode unfused-q4 "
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
    return json.loads((local_dir / "summary.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--artifacts-dir", required=True)
    ap.add_argument("--project", default="latent0")
    ap.add_argument("--ctrl-zone", default="europe-west1-b")
    ap.add_argument("--draft-model", default=DRAFT_MODEL_ID)
    ap.add_argument("--skip-nopack", action="store_true", help="Skip Regime 1 (baseline without .p4x32)")
    args = ap.parse_args()

    tarball = pathlib.Path(args.tarball).resolve()
    artifacts_dir = pathlib.Path(args.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"
    env_fleet = {**os.environ, "GCP_PROJECT_ID": args.project, "GCP_ZONE": args.ctrl_zone}
    bench_vm = f"l0b-{run_id}"
    worker_vms = [(f"l0w-{run_id}-{s.idx}", s) for s in DEFAULT_WORKERS]
    created_workers: list[tuple[str, str]] = []  # (vm_name, zone)
    t_run_start = time.monotonic()
    ttl_epoch = int(time.time()) + 75 * 60

    with tempfile.TemporaryDirectory(prefix="l0-106b-hetero-") as td:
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
        worker_startup.write_text("#!/usr/bin/env bash\nsystemd-run --on-active=75m /sbin/poweroff\n", encoding="utf-8")

        try:
            print(f"==> Provisioning control plane VM {bench_vm} (c3-standard-8 @ {args.ctrl_zone})...")
            run([
                "bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-up", bench_vm,
                "--machine-type", "c3-standard-8", "--boot-disk-size", "60",
                "--max-runtime-min", "75", "--zone", args.ctrl_zone,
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
                f"LATENT0_FV_POOL=6 LATENT0_FV_POOL_LOW=1 "
                f"bash /tmp/bench-control-plane.sh",
            )
            (artifacts_dir / "bootstrap-ctrl.log").write_text(ctrl_out, encoding="utf-8")
            m = re.search(r"COORD_PUB=([0-9a-f]{64})", ctrl_out)
            if not m:
                raise RuntimeError("COORD_PUB missing from bench-control-plane output")
            coord_pub = m.group(1)
            print(f"==> Control plane ready at {bench_ip} ({args.ctrl_zone}, COORD_PUB={coord_pub[:16]}...)")

            restart_api(bench_vm, args.project, args.ctrl_zone, log_suffix="r1-nopack")

            print("==> Provisioning 3 genuinely heterogeneous multi-region worker VMs in parallel...")
            def _create_and_stage(pair: tuple[str, WorkerSpec]) -> dict:
                w, spec = pair
                print(f"  Creating {w}: {spec.desc}")
                run([
                    "gcloud", "compute", "instances", "create", w,
                    f"--project={args.project}",
                    f"--zone={spec.zone}",
                    f"--machine-type={spec.machine_type}",
                    f"--boot-disk-size={spec.disk_gb}GB",
                    f"--boot-disk-type={spec.disk_type}",
                    "--image-family=ubuntu-2404-lts-amd64",
                    "--image-project=ubuntu-os-cloud",
                    "--scopes=storage-ro",
                    "--tags=latent0-stable",
                    f"--labels=latent0-role=worker,latent0-ttl={ttl_epoch},latent0-run={run_id}",
                    f"--metadata-from-file=startup-script={worker_startup}",
                    "--quiet",
                ])
                created_workers.append((w, spec.zone))
                wait_ssh(w, args.project, spec.zone)
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    str(cli_bin), str(tunnel_key), str(tls_crt), str(tls_key),
                    str(REPO_ROOT / "deploy/bench-worker-start.sh"),
                    str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                    f"{w}:/tmp/", f"--project={args.project}", f"--zone={spec.zone}",
                ])
                hw = probe_worker_hw(w, spec, args.project, bench_ip)
                print(
                    f"  [HW {w} @ {spec.zone}] CPU={hw['cpu_model']} ISA={hw['isa']} "
                    f"RAM={hw['ram_mib']}MiB RTT={hw['rtt']} Disk={hw['disk_direct_read']}"
                )
                return hw

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                hw_inventory = list(pool.map(_create_and_stage, worker_vms))
            (artifacts_dir / "hardware-inventory.json").write_text(json.dumps(hw_inventory, indent=2), encoding="utf-8")

            all_results: list[dict] = []
            logs_dir = artifacts_dir / "logs"

            # REGIME 1: Baseline without .p4x32 cache, serial loads, no prefetch, no draft
            if not args.skip_nopack:
                print("\n==================== REGIME 1: Heterogeneous 106B Baseline (no .p4x32, serial, no prefetch, k=0) ====================")
                start_workers(worker_vms, args.project, bench_ip=bench_ip, coord_pub=coord_pub, packed_cache=0, load_concurrency=1, prefetch_experts=0)
                wait_workers_online(bench_vm, args.project, args.ctrl_zone, expect=3)
                s_r1 = run_regime(
                    bench_vm, args.project, args.ctrl_zone,
                    regime_name="hetero-nopack-nospec",
                    test_ids="text-decode-4,text-decode-32",
                    artifacts_dir=artifacts_dir,
                )
                ram_r1 = collect_worker_metrics(worker_vms, args.project, logs_dir / "workers", "r1-nopack")
                all_results.append({"regime": "hetero-nopack-nospec", "packed": 0, "conc": 1, "prefetch": 0, "draft": None, "worker_ram": ram_r1, "summary": s_r1})

            # REGIME 2: Prepacked .p4x32 + parallel ensure_many(4) + bounded cross-layer prefetch, k=0
            print("\n==================== REGIME 2: Heterogeneous 106B Prepacked .p4x32 + Parallel Prefetch (k=0) ====================")
            restart_api(bench_vm, args.project, args.ctrl_zone, log_suffix="r2-p4x32")
            start_workers(worker_vms, args.project, bench_ip=bench_ip, coord_pub=coord_pub, packed_cache=1, load_concurrency=4, prefetch_experts=1)
            wait_workers_online(bench_vm, args.project, args.ctrl_zone, expect=3)
            # First pass populates `.p4x32` on touched experts; second pass (`text-decode-32`) hits `.p4x32` zero-copy!
            s_r2_warm = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="hetero-p4x32-warm",
                test_ids="text-decode-4,text-decode-32",
                artifacts_dir=artifacts_dir,
            )
            ram_r2_warm = collect_worker_metrics(worker_vms, args.project, logs_dir / "workers", "r2-p4x32-warm")
            all_results.append({"regime": "hetero-p4x32-warm", "packed": 1, "conc": 4, "prefetch": 1, "draft": None, "worker_ram": ram_r2_warm, "summary": s_r2_warm})

            # Repeat steady-state `text-decode-32` with `.p4x32` already persisted on disk for honest steady-state measurement
            s_r2_steady = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="hetero-p4x32-nospec",
                test_ids="text-decode-32",
                artifacts_dir=artifacts_dir,
            )
            ram_r2 = collect_worker_metrics(worker_vms, args.project, logs_dir / "workers", "r2-p4x32-steady")
            all_results.append({"regime": "hetero-p4x32-nospec", "packed": 1, "conc": 4, "prefetch": 1, "draft": None, "worker_ram": ram_r2, "summary": s_r2_steady})

            # REGIME 3: Prepacked .p4x32 + parallel prefetch + compatible Q8 speculative draft (`GLM-4.5-DRAFT-0.6B-v3.0`, adaptive_k)
            print(f"\n==================== REGIME 3: Heterogeneous 106B .p4x32 + Prefetch + Speculative Draft ({args.draft_model}) ====================")
            restart_api(bench_vm, args.project, args.ctrl_zone, log_suffix="r3-spec", draft_model=args.draft_model)
            wait_workers_online(bench_vm, args.project, args.ctrl_zone, expect=3)
            s_r3 = run_regime(
                bench_vm, args.project, args.ctrl_zone,
                regime_name="hetero-p4x32-spec",
                test_ids="text-decode-4,text-decode-32",
                artifacts_dir=artifacts_dir,
            )
            ram_r3 = collect_worker_metrics(worker_vms, args.project, logs_dir / "workers", "r3-spec")
            all_results.append({"regime": "hetero-p4x32-spec", "packed": 1, "conc": 4, "prefetch": 1, "draft": args.draft_model, "worker_ram": ram_r3, "summary": s_r3})

            (logs_dir / "ctrl").mkdir(parents=True, exist_ok=True)
            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
                f"{bench_vm}:/opt/latent0/logs/.", str(logs_dir / "ctrl"),
                f"--project={args.project}", f"--zone={args.ctrl_zone}",
            ], check=False)

            wall_total_s = time.monotonic() - t_run_start
            total_hr_usd = 0.4176 + sum(s.hourly_usd for _, s in worker_vms)
            cost_usd = (wall_total_s / 3600.0) * total_hr_usd
            report = {
                "model": "zai-org/GLM-4.5-Air#unfused-q4",
                "draft_model": args.draft_model,
                "tarball": tarball.name,
                "wall_total_s": round(wall_total_s, 1),
                "hourly_usd": round(total_hr_usd, 4),
                "est_cost_usd": round(cost_usd, 4),
                "hardware_inventory": hw_inventory,
                "regimes": all_results,
            }
            (artifacts_dir / "bench-106b-hetero-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

            print(f"\n==> Heterogeneous Multi-Region 106B Benchmark Complete in {wall_total_s:.1f}s (est cost ${cost_usd:.4f})!")
            print(f"{'Regime':<22} {'Decode tok/s':>12} {'ms/tok':>8} {'TTFT ms':>9} {'Rounds/t':>8} {'MB/tok':>7} {'Hit%':>6} {'Reloads':>8} {'P4Hits':>7} {'Load_s':>7} {'Acc%':>6} {'VerifFail':>9}")
            for item in all_results:
                reg = item["regime"]
                req_path = artifacts_dir / reg / "text-decode-32-req0.json"
                if not req_path.is_file():
                    continue
                d = json.loads(req_path.read_text(encoding="utf-8"))
                r = d["report"]
                st = r["stats"]
                dec_s = sum(st["per_generated_token_wall_s"])
                tps = 32.0 / dec_s if dec_s > 0 else 0.0
                ms_t = dec_s * 1000.0 / 32.0
                ttft = st["prefill_wall_s"] * 1000.0
                ss = st["secret_sharing"]
                db = ss["decode_breakdown"]
                v = ss["verified"]
                rounds_t = db["rounds"] / 32.0
                mb_t = (db.get("bytes_up", 0) + db.get("bytes_down", 0)) / (32.0 * 1e6)
                hit_pct = v.get("avg_cache_hit_rate", 0.0) * 100.0
                reloads = v.get("total_reloads", 0)
                load_s = v.get("total_weight_load_s", 0.0)
                p4_hits = sum(wc.get("packed_hits", 0) for wc in v.get("worker_cache", []))
                vf = ss["mac_failures"] + v["receipts_rejected"]
                sp = st.get("speculative") or {}
                acc_pct = (100.0 * sp["accepted"] / sp["proposed"]) if sp.get("proposed") else 0.0
                print(
                    f"{reg:<22} {tps:>12.3f} {ms_t:>8.1f} {ttft:>9.1f} {rounds_t:>8.1f} {mb_t:>7.2f} "
                    f"{hit_pct:>5.1f}% {reloads:>8} {p4_hits:>7} {load_s:>6.1f}s {acc_pct:>5.1f}% {vf:>9}"
                )
        finally:
            # Always collect control-plane & worker logs BEFORE deleting VMs so errors are never blind.
            try:
                (artifacts_dir / "logs" / "ctrl").mkdir(parents=True, exist_ok=True)
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
                    f"{bench_vm}:/opt/latent0/logs/.", str(artifacts_dir / "logs" / "ctrl"),
                    f"--project={args.project}", f"--zone={args.ctrl_zone}",
                ], check=False)
                (artifacts_dir / "logs" / "workers").mkdir(parents=True, exist_ok=True)
                for w, z in created_workers:
                    run([
                        "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                        f"{w}:/tmp/worker.log", str(artifacts_dir / "logs" / "workers" / f"{w}-final.log"),
                        f"--project={args.project}", f"--zone={z}",
                    ], check=False)
            except Exception as e:
                print(f"  Warning: final log collection failed: {e}")
            print("==> Deleting all ephemeral multi-region worker & control-plane VMs...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        subprocess.run,
                        ["gcloud", "compute", "instances", "delete", w, f"--project={args.project}", f"--zone={z}", "--quiet"],
                        check=False,
                    )
                    for w, z in created_workers
                ]
                futs.append(
                    pool.submit(
                        subprocess.run,
                        ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-down", bench_vm, "--zone", args.ctrl_zone],
                        env=env_fleet,
                        check=False,
                    )
                )
                for f in futs:
                    f.result()


if __name__ == "__main__":
    main()
