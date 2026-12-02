#!/usr/bin/env python3
"""Register a Hugging Face model to the GCS registry bucket using a right-sized
ephemeral GCP VM (works both locally for users/agents with `gcloud` AND in GitHub Actions).

Re-running on an already-registered model cleanly overwrites its shards, signed manifest,
and aliases.json entry. Always deletes the ephemeral VM on completion, error, or Ctrl-C.

Examples:
  # Preview model size & VM sizing (spends $0):
  python3 scripts/register-model-cloud.py --hf-model Qwen/Qwen2.5-7B-Instruct --dry-run

  # Register a model locally using the Ubuntu 24.04 release tarball:
  python3 scripts/register-model-cloud.py \
      --hf-model Qwen/Qwen2.5-7B-Instruct \
      --tarball /tmp/l0-release/latent0-*.tar.gz \
      --signing-key-file ~/.config/latent0/coordinator-ed25519.key
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_signing_key_hex(explicit_path: str) -> str:
    env_hex = os.environ.get("COORDINATOR_SIGNING_KEY_HEX", "").strip()
    if env_hex and not explicit_path:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", env_hex):
            raise SystemExit("COORDINATOR_SIGNING_KEY_HEX must be exactly 64 hex characters (32-byte Ed25519 seed).")
        return env_hex

    candidates = []
    if explicit_path:
        candidates.append(pathlib.Path(explicit_path).expanduser())
    else:
        candidates.extend([
            pathlib.Path.home() / ".config" / "latent0" / "coordinator-ed25519.key",
            REPO_ROOT / ".latent0" / "coordinator-ed25519.key",
        ])

    for p in candidates:
        if p.is_file():
            raw = p.read_bytes()
            if len(raw) == 32:
                return raw.hex()
            text = raw.decode("utf-8", errors="ignore").strip()
            if re.fullmatch(r"[0-9a-fA-F]{64}", text):
                return text
            raise SystemExit(f"Invalid signing key file {p}: expected 32 raw bytes or 64 hex characters.")

    raise SystemExit(
        "Coordinator signing key not found. Set COORDINATOR_SIGNING_KEY_HEX or pass --signing-key-file "
        "(or save the 64-hex / 32-byte key at ~/.config/latent0/coordinator-ed25519.key)."
    )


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


def resolve_latent0_binary(tarball: str, explicit_bin: str, work_dir: pathlib.Path) -> pathlib.Path:
    if explicit_bin:
        p = pathlib.Path(explicit_bin).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"--latent0-bin not found: {p}")
        return p

    if tarball:
        matches = sorted(glob.glob(tarball)) if "*" in tarball else [tarball]
        if not matches or not pathlib.Path(matches[0]).is_file():
            raise SystemExit(f"Release tarball not found: {tarball}")
        bin_dir = work_dir / "bin-stage"
        bin_dir.mkdir(exist_ok=True)
        subprocess.run(
            [
                "tar", "-xzf", matches[0],
                "--strip-components=2", "-C", str(bin_dir),
                "--wildcards", "*/bin/latent0",
            ],
            check=True,
        )
        out = bin_dir / "latent0"
        out.chmod(0o755)
        return out

    for rel in ("target/release/latent0", "latent0"):
        p = REPO_ROOT / rel
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise SystemExit(
        "No latent0 binary found. Pass --tarball <ubuntu-24.04-release.tar.gz> or --latent0-bin <path>."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Register a Hugging Face model to the GCS registry via an ephemeral GCP VM.")
    ap.add_argument("--hf-model", required=True, help="Hugging Face model ID (e.g. Qwen/Qwen2.5-7B-Instruct)")
    ap.add_argument("--kernel-mode", default="auto", choices=["auto", "fused", "unfused", "unfused-q4"])
    ap.add_argument("--max-shard-bytes", type=int, default=16777216)
    ap.add_argument("--max-runtime-min", type=int, default=90)
    ap.add_argument("--machine-type", default="", help="Optional GCE machine type override")
    ap.add_argument("--status", default="beta", choices=["alpha", "beta", "stable"])
    ap.add_argument("--tarball", default="", help="Path/glob to Ubuntu 24.04 release tarball (latent0-*.tar.gz)")
    ap.add_argument("--latent0-bin", default="", help="Path to Ubuntu 24.04-compatible latent0 binary")
    ap.add_argument("--signing-key-file", default="", help="Path to coordinator Ed25519 key (32 bytes or 64 hex)")
    ap.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "latent0"))
    ap.add_argument("--zone", default=os.environ.get("GCP_ZONE", "europe-west1-b"))
    ap.add_argument("--registry-bucket", default=os.environ.get("LATENT0_REGISTRY_BUCKET", "gs://registry.latent0.com"))
    ap.add_argument("--cdn-host", default=os.environ.get("LATENT0_CDN_HOST", "registry.latent0.com"))
    ap.add_argument("--vm-sa", default=os.environ.get("GCP_REGISTRAR_VM_SA", ""))
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}"))
    ap.add_argument("--dry-run", action="store_true", help="Print HF sizing plan and exit without creating a VM")
    ap.add_argument("--update-catalog", action="store_true", help="Write the validated entry into models.json locally")
    ap.add_argument("--emit-entry", default="", help="Write the validated models.json entry snippet to this path")
    ap.add_argument("--summary-out", default="", help="Write markdown summary to this path (e.g. $GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()

    plan_env = os.environ.copy()
    plan_env["HF_MODEL"] = args.hf_model
    plan_env["KERNEL_MODE"] = args.kernel_mode
    if args.machine_type:
        plan_env["MACHINE_TYPE"] = args.machine_type

    plan_text = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "deploy/plan-model-registration.py")],
        cwd=REPO_ROOT, env=plan_env, text=True,
    )
    plan = json.loads(plan_text)
    print(json.dumps(plan, indent=2))

    if args.dry_run:
        print(
            f"\nDry run: would provision {plan['machine_type']} ({plan['disk_size_gb']} GB pd-ssd, "
            f"~${plan['est_usd_per_hr']}/hr, auto-poweroff {args.max_runtime_min}m) "
            f"to register {plan['hf_model']} ({plan['kernel_mode']}) -> {args.registry_bucket}"
        )
        return

    if not shutil.which("gcloud"):
        raise SystemExit("`gcloud` CLI is required to provision the registrar VM.")

    key_hex = load_signing_key_hex(args.signing_key_file)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    bucket_uri = f"gs://{args.registry_bucket.removeprefix('gs://').strip('/')}"

    def _handle_signal(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    with tempfile.TemporaryDirectory(prefix="l0-register-") as tmp_str:
        work_dir = pathlib.Path(tmp_str)
        plan_file = work_dir / "plan.json"
        plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        # Fetch HF config.json locally for models.json catalog generation
        hf_cfg_file = work_dir / "hf-config.json"
        req = urllib.request.Request(
            f"https://huggingface.co/{plan['hf_model']}/raw/main/config.json",
            headers={
                "User-Agent": "latent0-registrar/1.0",
                **({"Authorization": f"Bearer {hf_token}"} if hf_token else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            hf_cfg_file.write_bytes(resp.read())

        latent0_bin = resolve_latent0_binary(args.tarball, args.latent0_bin, work_dir)
        print(f"Using latent0 binary: {latent0_bin}")

        # GC any expired registrar VMs before creating a new one (never touches stable or bench VMs)
        now = int(time.time())
        old_rows = subprocess.run(
            [
                "gcloud", "compute", "instances", "list",
                f"--project={args.project}",
                "--filter=labels.latent0-role=registrar",
                "--format=value(name,zone.basename(),labels.latent0-ttl)",
            ],
            capture_output=True, text=True, check=False,
        ).stdout.splitlines()
        for row in old_rows:
            parts = row.split("\t")
            if len(parts) == 3 and parts[2].isdigit() and now >= int(parts[2]):
                print(f"Deleting expired registrar VM {parts[0]} ({parts[1]})...")
                subprocess.run(
                    ["gcloud", "compute", "instances", "delete", parts[0],
                     f"--project={args.project}", f"--zone={parts[1]}", "--quiet"],
                    check=False,
                )

        vm_name = f"l0reg-{args.run_id}"
        ttl_epoch = now + args.max_runtime_min * 60
        startup = work_dir / "startup.sh"
        startup.write_text(
            f"#!/usr/bin/env bash\nsystemd-run --on-active={args.max_runtime_min}m /sbin/poweroff\n",
            encoding="utf-8",
        )

        boot_disk_type = (
            "pd-balanced"
            if plan["machine_type"].startswith(("c3", "c4"))
            else "pd-ssd"
        )
        create_cmd = [
            "gcloud", "compute", "instances", "create", vm_name,
            f"--project={args.project}",
            f"--zone={args.zone}",
            f"--machine-type={plan['machine_type']}",
            f"--boot-disk-size={plan['disk_size_gb']}GB",
            f"--boot-disk-type={boot_disk_type}",
            "--image-family=ubuntu-2404-lts-amd64",
            "--image-project=ubuntu-os-cloud",
            "--scopes=storage-rw",
            "--tags=latent0-stable",
            f"--labels=latent0-role=registrar,latent0-ttl={ttl_epoch}",
            f"--metadata-from-file=startup-script={startup}",
            "--quiet",
        ]
        if args.vm_sa.strip():
            create_cmd.append(f"--service-account={args.vm_sa.strip()}")

        vm_created = False
        report = {}
        manifest_file = work_dir / "manifest.json"
        try:
            print(
                f"Creating ephemeral registrar VM {vm_name} "
                f"({plan['machine_type']}, {plan['disk_size_gb']}GB pd-ssd, auto-poweroff={args.max_runtime_min}m)..."
            )
            subprocess.run(create_cmd, check=True)
            vm_created = True
            wait_ssh(vm_name, args.project, args.zone)

            subprocess.run(
                [
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    str(latent0_bin), str(REPO_ROOT / "deploy/register-on-vm.sh"),
                    f"{vm_name}:/tmp/", f"--project={args.project}", f"--zone={args.zone}",
                ],
                check=True,
            )

            ssh_cmd = [
                "gcloud", "compute", "ssh", vm_name, "--tunnel-through-iap", "--quiet",
                f"--project={args.project}", f"--zone={args.zone}",
                f"--command=bash /tmp/register-on-vm.sh '{plan['hf_model']}' '{plan['kernel_mode']}' "
                f"'{args.max_shard_bytes}' '{bucket_uri}' 'https://{args.cdn_host}'",
            ]
            subprocess.run(ssh_cmd, input=f"{key_hex}\n{hf_token}\n", text=True, check=True)

            subprocess.run(
                [
                    "gcloud", "compute", "scp", "--tunnel-through-iap", "--quiet",
                    f"{vm_name}:/tmp/l0-reg/report.json",
                    f"{vm_name}:/tmp/l0-reg/manifest.json",
                    str(work_dir),
                    f"--project={args.project}", f"--zone={args.zone}",
                ],
                check=True,
            )
            report = json.loads((work_dir / "report.json").read_text(encoding="utf-8"))
        finally:
            if vm_created:
                print(f"Deleting ephemeral registrar VM {vm_name}...")
                subprocess.run(
                    [
                        "gcloud", "compute", "instances", "delete", vm_name,
                        f"--project={args.project}", f"--zone={args.zone}", "--quiet",
                    ],
                    check=False,
                )

        # Generate and validate models.json entry
        models_target = REPO_ROOT / "models.json"
        if not args.update_catalog:
            tmp_models = work_dir / "models.json"
            shutil.copy(models_target, tmp_models)
            models_arg = str(tmp_models)
        else:
            models_arg = str(models_target)

        entry_file = pathlib.Path(args.emit_entry) if args.emit_entry else (work_dir / "catalog-entry.json")
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "deploy/update-models-catalog.py"),
                "--plan", str(plan_file),
                "--manifest", str(manifest_file),
                "--config", str(hf_cfg_file),
                "--status", args.status,
                "--models-file", models_arg,
                "--emit-entry", str(entry_file),
            ],
            cwd=REPO_ROOT, check=True,
        )

        entry_text = entry_file.read_text(encoding="utf-8")
        digest = report.get("model_digest", "n/a")
        shards = report.get("shards", 0)
        kernel_mb = round(int(report.get("kernel_bytes", 0)) / 1e6)

        print("\n=== Validated models.json entry ===")
        print(entry_text)

        summary_md = "\n".join([
            "### Latent0 Model Registration",
            "",
            f"- **HF Model:** `{plan['hf_model']}` (`{plan['model_key']}`, `{plan['kernel_mode']}`)",
            f"- **Source Size:** ~{plan['source_gib']} GiB → ephemeral VM `{vm_name}` (`{plan['machine_type']}`, {plan['disk_size_gb']} GB SSD — **deleted**)",
            f"- **Digest:** `{digest}` ({shards} shards, ~{kernel_mb} MB kernel)",
            f"- **Bucket:** `{bucket_uri}` (CDN: https://{args.cdn_host}/aliases.json)",
            "",
            "### `models.json` entry to add / update",
            "```json",
            entry_text.strip(),
            "```",
        ])
        if args.summary_out:
            with open(args.summary_out, "a", encoding="utf-8") as sf:
                sf.write(summary_md + "\n")


if __name__ == "__main__":
    main()
