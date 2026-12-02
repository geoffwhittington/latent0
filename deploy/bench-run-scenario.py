#!/usr/bin/env python3
"""Run real verified inference benchmark tests from tests.json on the ephemeral Bench VM
against the live multi-VM worker fleet, enforce assertions, collect rich metrics, and
write JSON results to /opt/latent0/run-artifacts/<safe-label>/summary.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import zlib


def write_synthetic_grid_png(dest: pathlib.Path, width: int = 256, height: int = 256) -> None:
    """Write a crisp 256x256 RGB PNG (red circle + blue square on white) using stdlib only."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            # Red circle centered at (80, 128), radius 48
            dx, dy = x - 80, y - 128
            if dx * dx + dy * dy <= 48 * 48:
                raw.extend((220, 24, 24))
            # Blue square at x in [150, 230], y in [88, 168]
            elif 150 <= x <= 230 and 88 <= y <= 168:
                raw.extend((24, 60, 220))
            else:
                raw.extend((255, 255, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(png)


def dir_size_bytes(path: pathlib.Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) recursively under path (0, 0 if missing)."""
    if not path.exists():
        return (0, 0)
    files = 0
    total = 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            p = pathlib.Path(root) / n
            try:
                if p.is_file():
                    files += 1
                    total += p.stat().st_size
            except OSError:
                pass
    return (files, total)


def measure_client_disk_footprint(registry_dir: pathlib.Path) -> dict:
    shard_cnt, shard_bytes = dir_size_bytes(registry_dir / "cdn" / "shards")
    client_cnt, client_bytes = dir_size_bytes(registry_dir / "client-cache")
    fv_cnt, fv_bytes = dir_size_bytes(registry_dir / "client-verifier")
    hf_home = pathlib.Path(os.environ.get("HF_HOME") or (pathlib.Path.home() / ".cache" / "huggingface"))
    hf_cnt, hf_bytes = dir_size_bytes(hf_home)
    return {
        "local_shards_files": shard_cnt,
        "local_shards_mib": round(shard_bytes / (1024 * 1024), 2),
        "client_bundle_files": client_cnt,
        "client_bundle_mib": round(client_bytes / (1024 * 1024), 2),
        "fvpool_files": fv_cnt,
        "fvpool_mib": round(fv_bytes / (1024 * 1024), 2),
        "hf_cache_files": hf_cnt,
        "hf_cache_mib": round(hf_bytes / (1024 * 1024), 2),
        "total_client_mib": round((shard_bytes + client_bytes + fv_bytes + hf_bytes) / (1024 * 1024), 2),
    }


def resolve_model_digest(registry_dir: pathlib.Path, hf_id: str, kernel_mode: str) -> str:
    aliases_path = registry_dir / "aliases.json"
    if not aliases_path.is_file():
        raise SystemExit(f"Registry aliases.json missing at {aliases_path}")
    aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
    alias = f"{hf_id}#{kernel_mode}"
    digest = aliases.get(alias)
    if not digest:
        available = ", ".join(sorted(aliases.keys())) or "(none)"
        raise SystemExit(
            f"Model '{alias}' is not registered in the registry bucket (available: {available}). "
            f"Run 'Register Model to Registry' for {hf_id} first."
        )
    return digest


def download_model_shards(
    registry_dir: pathlib.Path,
    hf_id: str,
    kernel_mode: str,
    cdn_url: str,
    registry_bucket: str = "",
) -> str:
    aliases_path = registry_dir / "aliases.json"
    if not aliases_path.is_file():
        raise SystemExit(f"Registry aliases.json missing at {aliases_path}")
    aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
    alias = f"{hf_id}#{kernel_mode}"
    digest = aliases.get(alias)
    if not digest:
        available = ", ".join(sorted(aliases.keys())) or "(none)"
        raise SystemExit(
            f"Model '{alias}' is not registered in the registry bucket (available: {available}). "
            f"Run 'Register Model to Registry' for {hf_id} first."
        )
    digest_hex = digest.removeprefix("sha256:")
    manifest_path = registry_dir / "manifests" / f"{digest_hex}.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Signed manifest missing at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest["body"]["shards"]
    shards_dir = registry_dir / "cdn" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    missing = []
    for s in shards:
        sh = s["shard_digest"].removeprefix("sha256:")
        dest = shards_dir / sh
        if not dest.is_file() or dest.stat().st_size != int(s["payload_bytes"]):
            missing.append((sh, dest))

    if missing:
        gcloud_bin = shutil.which("gcloud") or ("/snap/bin/gcloud" if os.path.isfile("/snap/bin/gcloud") else None)
        if registry_bucket and gcloud_bin:
            bucket = registry_bucket.rstrip("/")
            print(f"Downloading {len(missing)}/{len(shards)} shard(s) for {alias} directly from {bucket} via gcloud storage...")
            urls = "\n".join(f"{bucket}/shards/{sh}" for sh, _ in missing) + "\n"
            res = subprocess.run(
                [gcloud_bin, "storage", "cp", "-I", str(shards_dir)],
                input=urls, text=True, check=False,
            )
            if res.returncode == 0:
                still_missing = [
                    (sh, dest) for sh, dest in missing
                    if not dest.is_file()
                ]
                if not still_missing:
                    return digest
                missing = still_missing
                print(f"GCS fetch left {len(missing)} shard(s); falling back to HTTPS CDN for remainder...")
            else:
                print("GCS fast fetch failed; falling back to HTTPS CDN...")

        print(f"Downloading {len(missing)}/{len(shards)} shard(s) for {alias} from {cdn_url} onto bench VM...")

        def fetch_one(item: tuple[str, pathlib.Path]) -> None:
            sh, dest = item
            url = f"{cdn_url.rstrip('/')}/shards/{sh}"
            req = urllib.request.Request(url, headers={"User-Agent": "latent0-bench/1.0"})
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch_one, missing))
    else:
        print(f"All {len(shards)} shard(s) for {alias} already cached on bench VM.")
    return digest


def wait_for_workers(min_workers: int, timeout_s: int = 180) -> int:
    deadline = time.time() + timeout_s
    last = 0
    while time.time() < deadline:
        res = subprocess.run(
            [
                "docker", "compose", "-p", "latent0", "-f", "/opt/latent0/docker-compose.yml",
                "exec", "-T", "postgres", "psql", "-U", "latent0", "-d", "latent0", "-Atc",
                "SELECT count(*) FROM workers WHERE state IN ('online','available') AND last_seen_at > now() - interval '25 seconds'",
            ],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            last = int(res.stdout.strip())
            if last >= min_workers:
                print(f"Workers online and available: {last} / {min_workers}")
                return last
        time.sleep(2)
    raise SystemExit(f"Timed out waiting for {min_workers} online workers (only {last} available).")


def run_single_request(
    latent0_bin: str,
    hf_id: str,
    kernel_mode: str,
    prompt: str,
    max_tokens: int,
    report_path: pathlib.Path,
    registry_dir: pathlib.Path,
    cdn_url: str,
    image_path: str | None = None,
    mode: str = "hosted",
) -> dict:
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = "/opt/latent0/bench-client"
    env["LATENT0_API_URL"] = "http://127.0.0.1:8788"

    cmd = [
        latent0_bin, "run", prompt,
        "--model", hf_id,
        "--max-tokens", str(max_tokens),
        "--stats",
        "--report", str(report_path),
    ]
    if mode == "local":
        env["LATENT0_COORDINATOR_URL"] = "http://127.0.0.1:8787"
        env["LATENT0_REGISTRY_DIR"] = str(registry_dir)
        env["LATENT0_CDN_URL"] = cdn_url
        env.setdefault("LATENT0_FV_POOL", "2")
        if kernel_mode == "unfused-q4":
            env["LATENT0_SS_UNFUSED"] = "1"
            env["LATENT0_SS_Q4"] = "1"
        elif kernel_mode == "unfused":
            env["LATENT0_SS_UNFUSED"] = "1"
            env.pop("LATENT0_SS_Q4", None)
        else:
            env.pop("LATENT0_SS_UNFUSED", None)
            env.pop("LATENT0_SS_Q4", None)
        cmd.append("--local")
    else:
        # Hosted mode: prove the CLI needs NO coordinator URL, NO registry dir, NO CDN URL,
        # NO local shards, and NO local Freivalds setup.
        for k in ("LATENT0_COORDINATOR_URL", "LATENT0_REGISTRY_DIR", "LATENT0_CDN_URL", "LATENT0_CDN_DIR", "LATENT0_SS_UNFUSED", "LATENT0_SS_Q4", "LATENT0_LOCAL_INFERENCE"):
            env.pop(k, None)
    if image_path:
        cmd.extend(["--image", image_path])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"latent0 run exited {proc.returncode}: {proc.stderr[-1000:] or proc.stdout[-500:]}"
        )
    if not report_path.is_file():
        raise RuntimeError(f"latent0 run succeeded but did not write report {report_path}")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    data["_runner_elapsed_s"] = round(elapsed, 3)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--kernel-mode", required=True, choices=["fused", "unfused", "unfused-q4"])
    ap.add_argument("--test-ids", required=True, help="Comma-separated test IDs from tests.json")
    ap.add_argument("--min-workers", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cdn-url", default="https://registry.latent0.com")
    ap.add_argument("--registry-bucket", default="")
    ap.add_argument("--registry-dir", default="/var/lib/latent0/registry")
    ap.add_argument("--tests-file", default="/opt/latent0/current/tests.json")
    ap.add_argument("--latent0-bin", default="/opt/latent0/current/bin/latent0")
    ap.add_argument("--prepare-only", action="store_true", help="Warm thin client/verifier bundle & set pool before provisioning workers")
    ap.add_argument("--stage-shards", action="store_true", help="Legacy: download all model shards onto bench VM disk before running (default: off, streams over HTTP with 0 shards on disk)")
    ap.add_argument("--mode", choices=["hosted", "local"], default="hosted", help="Inference mode: hosted (default CLI -> /v1/chat/completions) or local (--local)")
    ap.add_argument("--expect-cheater", action="store_true", help="Security gate: expect >=1 malicious worker to be caught by Freivalds, replaced by a spare, and quarantined while inference succeeds")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_dir = pathlib.Path(args.registry_dir)

    scenario_t0 = time.monotonic()
    if args.stage_shards:
        digest = download_model_shards(registry_dir, args.hf_id, args.kernel_mode, args.cdn_url, args.registry_bucket)
    else:
        digest = resolve_model_digest(registry_dir, args.hf_id, args.kernel_mode)
    if args.prepare_only:
        if args.mode == "hosted":
            # If the decoupled standalone verifier is listening on 127.0.0.1:9090, pre-warm its
            # signed thin client bundle + fvpool on this single cheap control-plane VM BEFORE
            # provisioning the expensive multi-VM worker fleet (CLI itself still has 0 local files).
            try:
                with socket.create_connection(("127.0.0.1", 9090), timeout=2) as sock:
                    sock.settimeout(3600)
                    print(f"Hosted mode (decoupled verifier): pre-warming verifier bundle & fvpool for {args.hf_id} on 127.0.0.1:9090 before starting worker VMs...")
                    probe_obj = {
                        "model": args.hf_id,
                        "prompt": "",
                        "max_new_tokens": 1,
                        "shares": 0,
                        "worker_endpoints": [],
                    }
                    tok_file = pathlib.Path("/opt/latent0/verifier.token")
                    if tok_file.is_file():
                        probe_obj["auth_token"] = tok_file.read_text(encoding="utf-8").strip()
                    probe = json.dumps(probe_obj) + "\n"
                    sock.sendall(probe.encode("utf-8"))
                    resp = b""
                    while not resp.endswith(b"\n"):
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        resp += chunk
                    msg = resp.decode("utf-8", errors="replace").strip()
                    if "at least two shares" not in msg:
                        raise SystemExit(f"Decoupled verifier pre-warm failed for {args.hf_id}: {msg}")
                    fp = measure_client_disk_footprint(registry_dir)
                    print(f"Decoupled verifier pre-warm complete for {args.hf_id} in {time.monotonic() - scenario_t0:.1f}s. Verifier disk footprint: {json.dumps(fp)}")
                    return
            except OSError:
                pass
            print(f"Hosted mode: skipping client-side pre-warm for {args.hf_id} (CLI requires 0 local model weights, shards, or Freivalds).")
            return
        print(f"Pre-warming thin client bundle & verifier set pool for {args.hf_id} (0 local shards, before worker VMs start)...")
        env = os.environ.copy()
        env["XDG_CONFIG_HOME"] = "/opt/latent0/bench-client"
        env["LATENT0_API_URL"] = "http://127.0.0.1:8788"
        env["LATENT0_COORDINATOR_URL"] = "http://127.0.0.1:8787"
        env["LATENT0_REGISTRY_DIR"] = str(registry_dir)
        env["LATENT0_CDN_URL"] = args.cdn_url
        env.setdefault("LATENT0_FV_POOL", "2")
        if args.kernel_mode == "unfused-q4":
            env["LATENT0_SS_UNFUSED"] = "1"
            env["LATENT0_SS_Q4"] = "1"
        elif args.kernel_mode == "unfused":
            env["LATENT0_SS_UNFUSED"] = "1"
            env.pop("LATENT0_SS_Q4", None)
        else:
            env.pop("LATENT0_SS_UNFUSED", None)
            env.pop("LATENT0_SS_Q4", None)
        proc = subprocess.run(
            [args.latent0_bin, "run", "Warmup", "--model", args.hf_id, "--max-tokens", "1", "--local"],
            env=env, capture_output=True, text=True, timeout=3600, check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 and "not enough" not in combined.lower() and "no workers" not in combined.lower() and "online" not in combined.lower():
            raise SystemExit(f"Client pre-warm failed (exit {proc.returncode}): {combined[-1200:]}")
        fp = measure_client_disk_footprint(registry_dir)
        print(f"Thin client pre-warm complete for {args.hf_id} in {time.monotonic() - scenario_t0:.1f}s. Client disk footprint: {json.dumps(fp)}")
        if proc.stderr:
            for line in proc.stderr.splitlines():
                if any(k in line for k in ("thin client", "verifier", "freivalds", "local LM head")):
                    print(f"  [client] {line}")
        return

    online_workers = wait_for_workers(args.min_workers)

    tests_doc = json.loads(pathlib.Path(args.tests_file).read_text(encoding="utf-8"))
    test_map = {t["id"]: t for t in tests_doc["tests"]}
    requested_ids = [t.strip() for t in args.test_ids.split(",") if t.strip()]

    results = []
    any_failed = False

    for tid in requested_ids:
        t = test_map.get(tid)
        if not t:
            results.append({"test_id": tid, "passed": False, "error": f"unknown test_id '{tid}'"})
            any_failed = True
            continue
        if t["modality"] not in ("text", "image"):
            results.append({
                "test_id": tid,
                "passed": False,
                "error": f"modality '{t['modality']}' is not yet wired in remote bench runner",
            })
            any_failed = True
            continue

        image_path: str | None = None
        if t["modality"] == "image":
            img_file = out_dir / f"{tid}-input.png"
            write_synthetic_grid_png(img_file)
            image_path = str(img_file)

        prompt = t["inputs"]["prompt"]
        max_tokens = int(t["generation"]["max_tokens"])
        num_reqs = max(1, int(t["generation"].get("requests", 1)))
        assertions = t.get("assertions") or {}
        max_rejected = int(assertions.get("rejected_receipts", 0))
        min_tps = assertions.get("min_tok_per_s")

        print(f"==> Running test '{tid}' (modality={t['modality']}, requests={num_reqs}, max_tokens={max_tokens}) on {args.hf_id}")
        req_outcomes = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_reqs) as pool:
                futs = [
                    pool.submit(
                        run_single_request,
                        args.latent0_bin,
                        args.hf_id,
                        args.kernel_mode,
                        prompt,
                        max_tokens,
                        out_dir / f"{tid}-req{i}.json",
                        registry_dir,
                        args.cdn_url,
                        image_path,
                        args.mode,
                    )
                    for i in range(num_reqs)
                ]
                for f in futs:
                    req_outcomes.append(f.result())

            total_verified = 0
            total_rejected = 0
            total_verif_failures = 0
            total_completion_tokens = 0
            total_prompt_tokens = 0
            total_wall_s = 0.0
            total_round_trips = 0
            total_bytes_up = 0
            total_bytes_down = 0
            total_cdn_bytes = 0
            ttft_samples_s: list[float] = []
            decode_tok_times: list[float] = []
            fetch_samples_s: list[float] = []
            failures = []

            for idx, r in enumerate(req_outcomes):
                stats = (r.get("report") or {}).get("stats") or {}
                ss = stats.get("secret_sharing") or {}
                ver = ss.get("verified") or {}

                v_ok = int(ver.get("receipts_verified") or 0)
                v_rej = int(ver.get("receipts_rejected") or 0)
                mac_fail = int(ss.get("mac_failures") or 0)
                cheaters = len(ss.get("cheaters_identified") or [])
                v_failures = v_rej + mac_fail + cheaters

                comp_toks = int(r.get("completion_tokens") or 0)
                prompt_toks = int(r.get("prompt_tokens") or 0)
                wall_s = float(stats.get("wall_s") or r.get("wall_s") or r.get("_runner_elapsed_s") or 0.0)
                prefill_s = float(stats.get("prefill_wall_s") or 0.0)
                if prefill_s > 0:
                    ttft_samples_s.append(prefill_s)
                per_tok = stats.get("per_generated_token_wall_s") or []
                decode_tok_times.extend(float(x) for x in per_tok if float(x) > 0)

                bytes_up = int(ss.get("bytes_up") or stats.get("bytes_up") or 0)
                bytes_down = int(ss.get("bytes_down_wire") or ss.get("bytes_down") or stats.get("bytes_down") or 0)
                ready_entries = [
                    entry[1] for entry in (ver.get("ready") or [])
                    if isinstance(entry, list) and len(entry) >= 2 and isinstance(entry[1], dict)
                ]
                cdn_dl = sum(int(e.get("fetch", {}).get("bytes_downloaded") or 0) for e in ready_entries)
                req_fetch_s = max((float(e.get("fetch", {}).get("fetch_s") or 0.0) for e in ready_entries), default=0.0)
                if req_fetch_s > 0:
                    fetch_samples_s.append(req_fetch_s)

                tps = (comp_toks / wall_s) if wall_s > 0 else 0.0

                total_verified += v_ok
                total_rejected += v_rej
                total_verif_failures += v_failures
                total_completion_tokens += comp_toks
                total_prompt_tokens += prompt_toks
                total_wall_s += wall_s
                total_round_trips += int(stats.get("round_trips") or ss.get("rounds") or 0)
                total_bytes_up += bytes_up
                total_bytes_down += bytes_down
                total_cdn_bytes += cdn_dl

                if v_ok <= 0:
                    failures.append(f"req{idx}: receipts_verified=0 (expected >0)")
                if not args.expect_cheater:
                    if v_rej > max_rejected:
                        failures.append(f"req{idx}: receipts_rejected={v_rej} > {max_rejected}")
                    if mac_fail > 0 or cheaters > 0:
                        failures.append(f"req{idx}: mac_failures={mac_fail}, cheaters={cheaters}")
                if comp_toks <= 0:
                    failures.append(f"req{idx}: completion_tokens=0")
                if min_tps is not None and tps < float(min_tps):
                    failures.append(f"req{idx}: tok/s {tps:.2f} < min_tok_per_s {min_tps}")

            avg_tps = (total_completion_tokens / total_wall_s) if total_wall_s > 0 else 0.0
            decode_count = len(decode_tok_times)
            decode_wall = sum(decode_tok_times)
            decode_tps = round(decode_count / decode_wall, 3) if decode_count > 0 and decode_wall > 0 else None
            decode_ms_per_tok = round((decode_wall / decode_count) * 1000.0, 1) if decode_count > 0 else None
            ttft_ms = round((sum(ttft_samples_s) / len(ttft_samples_s)) * 1000.0, 1) if ttft_samples_s else None
            worker_fetch_s = round(max(fetch_samples_s), 3) if fetch_samples_s else None
            passed = len(failures) == 0
            if not passed:
                any_failed = True

            results.append({
                "test_id": tid,
                "passed": passed,
                "requests": num_reqs,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "wall_s": round(total_wall_s, 3),
                "ttft_ms": ttft_ms,
                "worker_fetch_s": worker_fetch_s,
                "tok_per_s": round(avg_tps, 3),
                "decode_tokens": decode_count,
                "decode_wall_s": round(decode_wall, 3),
                "decode_tok_per_s": decode_tps,
                "decode_ms_per_tok": decode_ms_per_tok,
                "round_trips": total_round_trips,
                "receipts_verified": total_verified,
                "receipts_rejected": total_rejected,
                "verification_failures": total_verif_failures,
                "net_bytes_up": total_bytes_up,
                "net_bytes_down": total_bytes_down,
                "net_bytes_total": total_bytes_up + total_bytes_down,
                "cdn_bytes_downloaded": total_cdn_bytes,
                "sample_output": (req_outcomes[0].get("text") or "")[:120],
                "failures": failures,
            })
            dec_str = f"{decode_tps:.3f} tok/s ({decode_ms_per_tok:.1f}ms/tok)" if decode_tps is not None else "n/a"
            print(
                f"    {'PASS' if passed else 'FAIL'} {tid}: {total_completion_tokens} tok in {total_wall_s:.2f}s "
                f"(TTFT={ttft_ms}ms, fetch={worker_fetch_s}s, e2e={avg_tps:.3f} tok/s, decode={dec_str}), "
                f"net={(total_bytes_up + total_bytes_down)/1e6:.2f}MB, receipts ok={total_verified} fail={total_verif_failures}"
            )
        except Exception as exc:
            any_failed = True
            results.append({"test_id": tid, "passed": False, "error": str(exc)})
            print(f"    FAIL {tid}: {exc}", file=sys.stderr)

    scenario_wall_s = round(time.monotonic() - scenario_t0, 2)
    ttft_vals = [r["ttft_ms"] for r in results if r.get("passed") and r.get("ttft_ms") is not None]
    decode_tests = [r for r in results if r.get("passed") and r.get("completion_tokens", 0) >= 4]
    tps_pool = decode_tests or [r for r in results if r.get("passed")]
    agg_comp = sum(r.get("completion_tokens", 0) for r in tps_pool)
    agg_wall = sum(r.get("wall_s", 0.0) for r in tps_pool)
    agg_dec_toks = sum(r.get("decode_tokens", 0) for r in results if r.get("passed"))
    agg_dec_wall = sum(r.get("decode_wall_s", 0.0) for r in results if r.get("passed"))
    agg_dec_tps = round(agg_dec_toks / agg_dec_wall, 3) if agg_dec_toks > 0 and agg_dec_wall > 0 else None
    agg_dec_ms = round((agg_dec_wall / agg_dec_toks) * 1000.0, 1) if agg_dec_toks > 0 else None
    fetch_vals = [r["worker_fetch_s"] for r in results if r.get("passed") and r.get("worker_fetch_s") is not None]

    client_fp = measure_client_disk_footprint(registry_dir)
    security_gate = None
    if args.expect_cheater:
        q_res = subprocess.run(
            [
                "docker", "compose", "-p", "latent0", "-f", "/opt/latent0/docker-compose.yml",
                "exec", "-T", "postgres", "psql", "-U", "latent0", "-d", "latent0", "-Atc",
                "SELECT count(*) FROM worker_perf WHERE tier='quarantined'",
            ],
            capture_output=True, text=True, check=False,
        )
        quarantined_cnt = int(q_res.stdout.strip()) if (q_res.returncode == 0 and q_res.stdout.strip().isdigit()) else 0
        total_caught = sum(r.get("verification_failures", 0) for r in results)
        security_ok = quarantined_cnt >= 1 or total_caught >= 1
        security_gate = {
            "expect_cheater": True,
            "cheaters_detected": total_caught,
            "workers_quarantined": quarantined_cnt,
            "gate_passed": security_ok,
        }
        if not security_ok:
            any_failed = True
            print(f"    FAIL security-gate: expected >=1 malicious worker caught & quarantined, got detected={total_caught}, quarantined={quarantined_cnt}", file=sys.stderr)
        else:
            print(f"    PASS security-gate: detected={total_caught}, quarantined_in_db={quarantined_cnt} (inference completed cleanly on honest workers!)")
    summary = {
        "label": args.label,
        "model_key": args.model_key,
        "hf_id": args.hf_id,
        "kernel_mode": args.kernel_mode,
        "model_digest": digest,
        "workers_online": online_workers,
        "passed": not any_failed,
        "tests_passed": sum(1 for r in results if r.get("passed")),
        "tests_total": len(results),
        "client_disk_footprint": client_fp,
        **({"security_gate": security_gate} if security_gate is not None else {}),
        "metrics": {
            "total_execution_s": scenario_wall_s,
            "inference_wall_s": round(sum(r.get("wall_s", 0.0) for r in results if r.get("passed")), 3),
            "ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 1) if ttft_vals else None,
            "worker_fetch_max_s": round(max(fetch_vals), 3) if fetch_vals else None,
            "tok_per_s": round(agg_comp / agg_wall, 3) if agg_wall > 0 else 0.0,
            "decode_tok_per_s": agg_dec_tps,
            "decode_ms_per_tok": agg_dec_ms,
            "decode_tokens": agg_dec_toks,
            "decode_wall_s": round(agg_dec_wall, 3),
            "verification_failures": sum(r.get("verification_failures", 0) for r in results),
            "receipts_verified": sum(r.get("receipts_verified", 0) for r in results),
            "net_bytes_transferred": sum(r.get("net_bytes_total", 0) for r in results),
            # Workers cache shards across tests; their `ready` report carries cumulative download bytes,
            # so max across tests reflects unique CDN shard bytes pulled rather than double-counting.
            "cdn_bytes_downloaded": max((r.get("cdn_bytes_downloaded", 0) for r in results), default=0),
            "round_trips": sum(r.get("round_trips", 0) for r in results),
        },
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if any_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
