#!/usr/bin/env python3
"""106B Sparse MoE (`zai-org/GLM-4.5-Air#unfused-q4`) Multi-VM Cloud Benchmark.

Provisions 1 ephemeral control-plane VM (`c3-standard-8`) + 3 separate worker VMs
(`c3-highmem-8`, 8 vCPU Sapphire Rapids AVX-512 VNNI, 64 GiB RAM, 120 GB pd-balanced disk),
matching the exact 8-vCPU per-party compute of the Qwen3-30B-A3B regression baseline.

Downloads the ~59.5 GiB 1-expert-per-shard `q4_g32` model ONCE per worker and builds the
Freivalds pool ONCE on the control plane, then runs 3 controlled regimes:
  1. `full-ram-61g`:      WORKER_MEM_MIB=62464 (100% resident in RAM, 0 evictions)
  2. `tight-ram-24g-lfu`: WORKER_MEM_MIB=24576 (~40% RAM budget, MoE TinyLFU + backbone pinning)
  3. `tight-ram-24g-lru`: WORKER_MEM_MIB=24576 (~40% RAM budget, pure recency LRU baseline)

Guaranteed ephemeral VM teardown in `finally:`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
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


def start_workers(
    workers: list[str],
    project: str,
    zone: str,
    *,
    bench_ip: str,
    coord_pub: str,
    mem_mib: int,
    evict_policy: str,
    cache_mib: int = 98304,
) -> None:
    def _one(w: str) -> str:
        return ssh(
            w, project, zone,
            f"BENCH_INTERNAL_IP='{bench_ip}' COORD_PUB='{coord_pub}' "
            f"WORKER_THREADS=8 WORKER_MEM_MIB={mem_mib} WORKER_CACHE_MIB={cache_mib} WORKER_SESSIONS=1 "
            f"LATENT0_EVICT_POLICY='{evict_policy}' LATENT0_CDN_CONCURRENCY=24 "
            f"bash /tmp/bench-worker-start.sh",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
        for w, out in zip(workers, pool.map(_one, workers)):
            last = out.strip().splitlines()[-1] if out.strip() else "ok"
            print(f"  [{w}] mem={mem_mib}MiB policy={evict_policy} -> {last}")


def restart_api(
    bench_vm: str,
    project: str,
    zone: str,
    *,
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
        "  LATENT0_API_PIECES='1' \\",
        "  LATENT0_API_MAX_CELL_BYTES='100000000000' \\",
        "  LATENT0_SIGNUP_GRANT_CREDITS='1000000' \\",
        "  LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 \\",
        "  LATENT0_FV_POOL=4 LATENT0_FV_POOL_LOW=1 \\",
        f"  /opt/latent0/current/bin/latent0-api --bind 127.0.0.1:8788 </dev/null >/opt/latent0/logs/api-{log_suffix}.log 2>&1 &",
        "for _ in $(seq 60); do curl -fsS http://127.0.0.1:8788/health >/dev/null 2>&1 && break; sleep 1; done",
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


def collect_worker_metrics(workers: list[str], project: str, zone: str, out_dir: pathlib.Path, tag: str) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_list = []
    for w in workers:
        ram_json = ssh(
            w, project, zone,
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
            "cdir=pathlib.Path.home().joinpath(\".local/share/latent0\"); "
            "cdir=cdir if cdir.is_dir() else pathlib.Path(\"/tmp/l0-worker-xdg\"); "
            "raw_f=list(cdir.rglob(\"sha256/*\")) if cdir.is_dir() else []; "
            "p4_f=list(cdir.rglob(\"packed/*.p4x32\")) if cdir.is_dir() else []; "
            "raw_mb=sum(x.stat().st_size for x in raw_f if x.is_file())/1e6; "
            "p4_mb=sum(x.stat().st_size for x in p4_f if x.is_file())/1e6; "
            "print(json.dumps({\"peak_ram_mib\":round(hwm/1024,1),\"rss_mib\":round(rss/1024,1),\"rss_anon_mib\":round(anon/1024,1),\"rss_file_mib\":round(file_rss/1024,1),\"raw_files\":len(raw_f),\"raw_mb\":round(raw_mb,1),\"p4_files\":len(p4_f),\"p4_mb\":round(p4_mb,1)}))'",
            check=False,
        ).strip()
        res_list.append({"vm": w, "metrics": ram_json})
        run([
            "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
            f"{w}:/tmp/worker.log", str(out_dir / f"{w}-{tag}.log"),
            f"--project={project}", f"--zone={zone}",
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
        f"--label bench:scaling-glm-4.5-air-18w --model-key glm-4.5-air "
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
    ap.add_argument("--zone", default="europe-west1-b")
    ap.add_argument("--tight-mem-mib", type=int, default=24576, help="Tight RAM budget MiB for LRU vs TinyLFU A/B (default 24576 = 24 GiB)")
    ap.add_argument("--worker-machine-type", default="c3-highmem-8", help="Worker GCE machine type (c3-highmem-8 for full+tight, c3-standard-8 for --tight-only)")
    ap.add_argument("--skip-full", action="store_true", help="Skip Regime 1 (full-ram-61g) and run only tight-RAM TinyLFU vs LRU A/B")
    ap.add_argument("--skip-tight-ab", action="store_true")
    ap.add_argument("--skip-lru", action="store_true", help="Skip pure-LRU Regime 3 (run only tight-RAM TinyLFU / lazy MoE home-net)")
    ap.add_argument("--steady-pass", action="store_true", help="Run an extra steady-state text-decode-32 pass after warm-up")
    ap.add_argument("--cache-mib", type=int, default=98304, help="Worker disk cache budget MiB")
    args = ap.parse_args()

    tarball = pathlib.Path(args.tarball).resolve()
    artifacts_dir = pathlib.Path(args.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"
    env_fleet = {**os.environ, "GCP_PROJECT_ID": args.project, "GCP_ZONE": args.zone}
    bench_vm = f"l0b-{run_id}"
    workers = [f"l0w-{run_id}-{i}" for i in (1, 2, 3)]
    created_workers: list[str] = []
    t_run_start = time.monotonic()
    ttl_epoch = int(time.time()) + 75 * 60

    with tempfile.TemporaryDirectory(prefix="l0-106b-") as td:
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
            print(f"==> Provisioning control plane VM {bench_vm} (c3-standard-8, 8 vCPU / 32 GiB)...")
            run([
                "bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-up", bench_vm,
                "--machine-type", "c3-standard-8", "--boot-disk-size", "60",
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
                f"LATENT0_SS_UNFUSED=1 LATENT0_SS_Q4=1 LATENT0_SPARSE_MOE=1 "
                f"LATENT0_FV_POOL=4 LATENT0_FV_POOL_LOW=1 "
                f"bash /tmp/bench-control-plane.sh",
            )
            (artifacts_dir / "bootstrap-ctrl.log").write_text(ctrl_out, encoding="utf-8")
            m = re.search(r"COORD_PUB=([0-9a-f]{64})", ctrl_out)
            if not m:
                raise RuntimeError("COORD_PUB missing from bench-control-plane output")
            coord_pub = m.group(1)
            print(f"==> Control plane ready at {bench_ip} (COORD_PUB={coord_pub[:16]}...)")

            # Restart API with LATENT0_API_PIECES=1 + LATENT0_API_MAX_CELL_BYTES=100GB so both
            # full-RAM 61GiB and tight-RAM 24GiB stay single-piece unsliced for sparse MoE!
            restart_api(bench_vm, args.project, args.zone, log_suffix="full61g")

            print(f"==> Provisioning 3 separate {args.worker_machine_type} worker VMs (120 GB pd-balanced)...")
            run([
                "gcloud", "compute", "instances", "create", *workers,
                f"--project={args.project}",
                f"--zone={args.zone}",
                f"--machine-type={args.worker_machine_type}",
                "--boot-disk-size=120GB",
                "--boot-disk-type=pd-balanced",
                "--image-family=ubuntu-2404-lts-amd64",
                "--image-project=ubuntu-os-cloud",
                "--scopes=storage-ro",
                "--tags=latent0-stable",
                f"--labels=latent0-role=worker,latent0-ttl={ttl_epoch},latent0-run={run_id}",
                f"--metadata-from-file=startup-script={worker_startup}",
                "--quiet",
            ])
            created_workers = list(workers)

            def _stage_worker(w: str) -> None:
                wait_ssh(w, args.project, args.zone)
                run([
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    str(cli_bin), str(tunnel_key), str(tls_crt), str(tls_key),
                    str(REPO_ROOT / "deploy/bench-worker-start.sh"),
                    str(REPO_ROOT / "deploy/bench-tls-tunnel.py"),
                    f"{w}:/tmp/", f"--project={args.project}", f"--zone={args.zone}",
                ])

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(_stage_worker, workers))

            all_results: list[dict] = []
            logs_dir = artifacts_dir / "logs"

            if not args.skip_full:
                # 1. Full-RAM 106B (61 GiB budget = 100% resident in RAM, downloads 57.7 GiB shards ONCE!)
                print("\n==================== REGIME 1: 106B Full-RAM (61 GiB / 100% resident) ====================")
                start_workers(workers, args.project, args.zone, bench_ip=bench_ip, coord_pub=coord_pub, mem_mib=62464, evict_policy="tinylfu")
                s_full = run_regime(
                    bench_vm, args.project, args.zone,
                    regime_name="full-ram-61g",
                    test_ids="text-short-next-token,text-decode-4,text-decode-32",
                    artifacts_dir=artifacts_dir,
                )
                ram_full = collect_worker_metrics(workers, args.project, args.zone, logs_dir / "workers", "full61g")
                all_results.append({"regime": "full-ram-61g", "mem_mib": 62464, "policy": "tinylfu", "worker_ram": ram_full, "summary": s_full})

            if not args.skip_tight_ab:
                # 2. Tight-RAM 106B with MoE TinyLFU + backbone pinning (24 GiB = ~40% of 57.7 GiB model)
                print(f"\n==================== REGIME 2: 106B Tight-RAM ({args.tight_mem_mib} MiB, MoE TinyLFU + backbone pinning) ====================")
                if not args.skip_full:
                    restart_api(bench_vm, args.project, args.zone, log_suffix="tight-lfu")
                start_workers(workers, args.project, args.zone, bench_ip=bench_ip, coord_pub=coord_pub, mem_mib=args.tight_mem_mib, evict_policy="tinylfu", cache_mib=args.cache_mib)
                s_lfu = run_regime(
                    bench_vm, args.project, args.zone,
                    regime_name="tight-ram-lfu",
                    test_ids="text-decode-4,text-decode-32",
                    artifacts_dir=artifacts_dir,
                )
                ram_lfu = collect_worker_metrics(workers, args.project, args.zone, logs_dir / "workers", "tight-lfu")
                all_results.append({"regime": "tight-ram-lfu", "mem_mib": args.tight_mem_mib, "policy": "tinylfu", "worker_ram": ram_lfu, "summary": s_lfu})

                if args.steady_pass:
                    print("\n==================== REGIME 2b: Steady-state 106B text-decode-32 (warm lazy .p4x32 cache) ====================")
                    s_steady = run_regime(
                        bench_vm, args.project, args.zone,
                        regime_name="tight-ram-lfu-steady",
                        test_ids="text-decode-32",
                        artifacts_dir=artifacts_dir,
                    )
                    ram_st = collect_worker_metrics(workers, args.project, args.zone, logs_dir / "workers", "tight-lfu-steady")
                    all_results.append({"regime": "tight-ram-lfu-steady", "mem_mib": args.tight_mem_mib, "policy": "tinylfu", "worker_ram": ram_st, "summary": s_steady})

                if not args.skip_lru:
                    # 3. Tight-RAM 106B with Pure LRU (24 GiB, identical warm disk cache!)
                    print(f"\n==================== REGIME 3: 106B Tight-RAM ({args.tight_mem_mib} MiB, Pure LRU baseline) ====================")
                    restart_api(bench_vm, args.project, args.zone, log_suffix="tight-lru")
                    start_workers(workers, args.project, args.zone, bench_ip=bench_ip, coord_pub=coord_pub, mem_mib=args.tight_mem_mib, evict_policy="lru")
                    s_lru = run_regime(
                        bench_vm, args.project, args.zone,
                        regime_name="tight-ram-lru",
                        test_ids="text-decode-4,text-decode-32",
                        artifacts_dir=artifacts_dir,
                    )
                    ram_lru = collect_worker_metrics(workers, args.project, args.zone, logs_dir / "workers", "tight-lru")
                    all_results.append({"regime": "tight-ram-lru", "mem_mib": args.tight_mem_mib, "policy": "lru", "worker_ram": ram_lru, "summary": s_lru})

            (logs_dir / "ctrl").mkdir(parents=True, exist_ok=True)
            run([
                "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet", "--recurse",
                f"{bench_vm}:/opt/latent0/logs/.", str(logs_dir / "ctrl"),
                f"--project={args.project}", f"--zone={args.zone}",
            ], check=False)

            wall_total_s = time.monotonic() - t_run_start
            w_hr = 0.5220 if "highmem" in args.worker_machine_type else 0.4176
            cost_usd = (wall_total_s / 3600.0) * (0.4176 + 3 * w_hr)
            report = {
                "model": "zai-org/GLM-4.5-Air#unfused-q4",
                "tarball": tarball.name,
                "wall_total_s": round(wall_total_s, 1),
                "est_cost_usd": round(cost_usd, 4),
                "regimes": all_results,
            }
            (artifacts_dir / "bench-106b-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

            print(f"\n==> 106B GLM-4.5-Air Benchmark Complete in {wall_total_s:.1f}s (est cost ${cost_usd:.4f})!")
            print(f"{'Regime':<16} {'Budget':>7} {'Policy':<8} {'Rounds/t':>8} {'MB/tok':>7} {'Decode tok/s':>12} {'ms/tok':>8} {'TTFT ms':>9} {'Hit%':>6} {'Reloads':>8} {'Load_s':>7} {'VerifFail':>9}")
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
                vf = ss["mac_failures"] + v["receipts_rejected"]
                print(
                    f"{reg:<16} {item['mem_mib']//1024:>5}GiB {item['policy']:<8} {rounds_t:>8.1f} {mb_t:>7.2f} "
                    f"{tps:>12.3f} {ms_t:>8.1f} {ttft:>9.1f} {hit_pct:>5.1f}% {reloads:>8} {load_s:>6.1f}s {vf:>9}"
                )
        finally:
            print("==> Deleting all ephemeral 106B worker & control-plane VMs...")
            if created_workers:
                subprocess.run(
                    ["gcloud", "compute", "instances", "delete", *created_workers, f"--project={args.project}", f"--zone={args.zone}", "--quiet"],
                    check=False,
                )
            subprocess.run(
                ["bash", str(REPO_ROOT / "scripts/fleet.sh"), "bench-down", bench_vm, "--zone", args.zone],
                env=env_fleet,
                check=False,
            )


if __name__ == "__main__":
    main()
