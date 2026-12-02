#!/usr/bin/env python3
"""Inspect a Hugging Face model repo and plan an appropriately sized ephemeral GCE VM
for `latent0 engine registry register`.

Reads:
  HF_MODEL          Required HF repo id (e.g. Qwen/Qwen2.5-7B-Instruct)
  HF_TOKEN          Optional HF bearer token for gated models
  MODEL_KEY         Optional override for models.json key
  FRIENDLY_NAME     Optional override for models.json friendly_name
  KERNEL_MODE       auto | fused | unfused (default: auto)
  MACHINE_TYPE      Optional explicit GCE machine type override
  DISK_SIZE_GB      Optional explicit boot disk size override (GiB)

Outputs a single JSON object to stdout with sizing and metadata.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GIB = 1 << 30


def hf_get_json(url: str, token: str | None) -> dict:
    headers = {"User-Agent": "latent0-registrar/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        hint = " (gated model? set HF_TOKEN secret)" if exc.code in (401, 403) else ""
        raise SystemExit(f"Hugging Face HTTP {exc.code} for {url}{hint}: {body}") from exc


def derive_model_key(hf_model: str) -> str:
    tail = hf_model.split("/")[-1].lower()
    tail = re.sub(r"-instruct$", "", tail)
    tail = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-._")
    if len(tail) < 2 or not tail[0].isalnum():
        tail = "m-" + tail
    return tail[:63]


def derive_friendly_name(hf_model: str) -> str:
    tail = hf_model.split("/")[-1]
    return tail.replace("-", " ").replace("_", " ").strip()


def estimate_source_bytes(meta: dict, cfg: dict) -> int:
    siblings = meta.get("siblings") or []
    safetensors_bytes = 0
    bin_bytes = 0
    for s in siblings:
        fname = s.get("rfilename", "")
        size = s.get("size") or (s.get("lfs") or {}).get("size") or 0
        if fname.endswith(".safetensors"):
            safetensors_bytes += int(size)
        elif fname.endswith(".bin") and "optimizer" not in fname and "training" not in fname:
            bin_bytes += int(size)
    if safetensors_bytes > 0:
        return safetensors_bytes
    if bin_bytes > 0:
        return bin_bytes

    # Fallback: estimate from config.json dimensions (BF16/FP16 = 2 bytes/param)
    text_cfg = cfg.get("text_config") or cfg
    h = int(text_cfg.get("hidden_size") or 1024)
    inter = int(text_cfg.get("intermediate_size") or (h * 4))
    nl = int(text_cfg.get("num_hidden_layers") or 12)
    vocab = int(text_cfg.get("vocab_size") or 32000)
    params = vocab * h * 2 + nl * (4 * h * h + 3 * h * inter)
    return params * 2


def pick_vm_sizing(source_bytes: int, kernel_mode: str) -> tuple[str, int, float]:
    """Return (machine_type, boot_disk_gb, est_usd_per_hr) in europe-west1."""
    src_gib = source_bytes / GIB
    # Disk holds: OS (~10 GiB) + HF cache (1x) + quantized shards (~1.5x fused / ~1.15x unfused / ~0.35x unfused-q4) + safety headroom
    if kernel_mode == "fused":
        shard_factor = 1.6
    elif kernel_mode == "unfused-q4":
        shard_factor = 0.45
    else:
        shard_factor = 1.25
    needed_disk = int(math.ceil(25 + src_gib * (1.0 + shard_factor) * 1.25))

    if src_gib <= 2.0:
        return "e2-standard-4", max(40, needed_disk), 0.15
    if src_gib <= 20.0:
        return "e2-standard-8", max(100, needed_disk), 0.29
    # Streaming matrix-by-matrix registration keeps peak RAM <= ~24 GiB through 72B/100B+
    if src_gib <= 160.0:
        return "e2-standard-16", max(160, needed_disk), 0.59
    return "n2d-highmem-16", max(450, needed_disk), 1.03


def main() -> None:
    hf_model = os.environ.get("HF_MODEL", "").strip()
    if not hf_model or "/" not in hf_model:
        raise SystemExit("HF_MODEL must be a Hugging Face repo id like 'owner/model-name'.")
    token = os.environ.get("HF_TOKEN", "").strip() or None

    quoted = urllib.parse.quote(hf_model, safe="/")
    meta = hf_get_json(f"https://huggingface.co/api/models/{quoted}?blobs=true", token)
    cfg = hf_get_json(f"https://huggingface.co/{quoted}/raw/main/config.json", token)

    # Check if already present in models.json so we reuse its key / kernel mode when unspecified
    existing: dict | None = None
    models_path = Path("models.json")
    if models_path.is_file():
        doc = json.loads(models_path.read_text(encoding="utf-8"))
        for m in doc.get("models", []):
            if m.get("hf_id") == hf_model or (
                os.environ.get("MODEL_KEY", "").strip()
                and m.get("key") == os.environ["MODEL_KEY"].strip()
            ):
                existing = m
                break

    model_key = (
        os.environ.get("MODEL_KEY", "").strip()
        or (existing["key"] if existing else derive_model_key(hf_model))
    )
    friendly_name = (
        os.environ.get("FRIENDLY_NAME", "").strip()
        or (existing["friendly_name"] if existing else derive_friendly_name(hf_model))
    )

    source_bytes = estimate_source_bytes(meta, cfg)
    src_gib = source_bytes / GIB

    req_mode = os.environ.get("KERNEL_MODE", "auto").strip().lower()
    if req_mode in ("fused", "unfused", "unfused-q4"):
        kernel_mode = req_mode
    elif existing:
        kernel_mode = existing["kernel"]["mode"]
    else:
        kernel_mode = "fused" if src_gib <= 7.0 else "unfused"

    machine_type, disk_gb, est_hr = pick_vm_sizing(source_bytes, kernel_mode)
    if os.environ.get("MACHINE_TYPE", "").strip():
        machine_type = os.environ["MACHINE_TYPE"].strip()
    if os.environ.get("DISK_SIZE_GB", "").strip():
        disk_gb = max(30, int(os.environ["DISK_SIZE_GB"].strip()))

    plan = {
        "hf_model": hf_model,
        "revision": meta.get("sha") or "main",
        "model_key": model_key,
        "friendly_name": friendly_name,
        "kernel_mode": kernel_mode,
        "source_bytes": source_bytes,
        "source_gib": round(src_gib, 2),
        "machine_type": machine_type,
        "disk_size_gb": disk_gb,
        "est_usd_per_hr": est_hr,
        "already_in_catalog": existing is not None,
    }
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
