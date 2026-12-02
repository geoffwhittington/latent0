#!/usr/bin/env python3
"""Add or update a registered model entry in models.json using the real signed
manifest and HF config.json, then validate against schemas/models.schema.json.

Usage:
  python3 deploy/update-models-catalog.py \
    --plan plan.json \
    --manifest manifest.json \
    --config config.json \
    --status beta
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ARCH_MAP = {
    "llama": "llama",
    "mistral": "llama",
    "gemma": "llama",
    "gemma2": "llama",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "qwen3_5": "qwen3_5",
    "qwen2_vl": "qwen2_vl",
    "qwen2_5_vl": "qwen2_vl",
    "qwen2_moe": "moe",
    "qwen3_moe": "moe",
    "mixtral": "moe",
    "deepseek_v2": "moe",
    "deepseek_v3": "moe",
    "glm": "glm",
    "chatglm": "glm",
    "glm4": "glm",
    "glm4v": "glm_v",
    "idefics3": "idefics3",
    "whisper": "whisper",
}


def map_architecture(cfg: dict) -> tuple[str, bool, bool]:
    """Return (schema_arch, is_vision, is_moe)."""
    raw_type = str(cfg.get("model_type") or "").lower()
    is_vision = bool(cfg.get("vision_config")) or raw_type in ("idefics3", "qwen2_vl", "qwen2_5_vl", "glm4v")
    text_cfg = cfg.get("text_config") or cfg
    num_experts = int(text_cfg.get("num_local_experts") or text_cfg.get("num_experts") or 0)
    is_moe = num_experts > 1

    if raw_type in ARCH_MAP:
        arch = ARCH_MAP[raw_type]
    elif is_moe:
        arch = "moe"
    elif is_vision:
        arch = "idefics3"
    else:
        arch = "llama"
    return arch, is_vision, is_moe


def compute_estimates(manifest: dict, cfg: dict, kernel_mode: str, is_moe: bool) -> dict:
    body = manifest.get("body") or {}
    arch = body.get("architecture") or {}
    text_cfg = cfg.get("text_config") or cfg

    nl = int(arch.get("num_layers") or text_cfg.get("num_hidden_layers") or 1)
    h = int(arch.get("hidden_size") or text_cfg.get("hidden_size") or 1024)
    n_heads = int(text_cfg.get("num_attention_heads") or 8)
    n_kv = int(text_cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(text_cfg.get("head_dim") or (h // max(1, n_heads)))

    # Measure exact kernel weight bytes per layer from the signed manifest tensors
    layer_bytes = [0] * (nl + 1)
    for t in body.get("tensors") or []:
        layer = min(int(t.get("layer", 0)), nl)
        rows = int(t.get("rows", 0))
        cols = int(t.get("cols", 0))
        es = 2 if t.get("dtype") == "i16" else 4
        layer_bytes[layer] += rows * cols * es + rows * 4

    total_kernel_bytes = sum(layer_bytes)
    decoder_bytes = sum(layer_bytes[:nl])
    per_layer_mib = round((decoder_bytes / max(1, nl)) / (1 << 20), 1)
    total_mib = total_kernel_bytes / (1 << 20)

    # Heuristic recommended pieces & worker RAM matching existing models.json entries
    if total_mib <= 1200:
        pieces = 1
        min_mem_mib = max(1024, int(math.ceil((total_mib * 2.0 + 512) / 512) * 512))
    elif total_mib <= 3500:
        pieces = 1
        min_mem_mib = max(2048, int(math.ceil((total_mib * 1.5 + 1024) / 1024) * 1024))
    elif total_mib <= 16000:
        pieces = 3
        min_mem_mib = max(4096, int(math.ceil((total_mib / pieces + 1536) / 1024) * 1024))
    elif total_mib <= 32000:
        pieces = 3
        min_mem_mib = max(8192, int(math.ceil((total_mib / pieces + 2048) / 1024) * 1024))
    elif total_mib <= 70000:
        pieces = 4
        min_mem_mib = max(16384, int(math.ceil((total_mib / pieces + 3072) / 1024) * 1024))
    else:
        pieces = 6
        min_mem_mib = max(32768, int(math.ceil((total_mib / pieces + 4096) / 1024) * 1024))

    # KV cache for 4k context (2 * nl * n_kv * head_dim * 4096 * 2 bytes)
    kv_mib = round((2 * nl * n_kv * head_dim * 4096 * 2) / (1 << 20), 1)
    # Approximate network bytes/token (shares across rounds)
    rounds_per_layer = 2 if kernel_mode == "fused" else 4
    net_bytes_per_token = int(h * 4 * rounds_per_layer * 4)

    moe_experts = None
    if is_moe:
        total_exp = int(text_cfg.get("num_local_experts") or text_cfg.get("num_experts") or 8)
        active_exp = int(text_cfg.get("num_experts_per_tok") or 2)
        moe_experts = {"total": total_exp, "active": active_exp}

    return {
        "weight_bytes_per_layer_mib": per_layer_mib,
        "supported_partition_boundaries": "layer",
        "min_worker_mem_mib": min_mem_mib,
        "recommended_pieces": pieces,
        "recommended_parties": 3,
        "kv_cache_mib_per_4k_ctx": kv_mib,
        "net_bytes_per_token": net_bytes_per_token,
        "gpu_compatible": True,
        "moe_experts": moe_experts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--status", default="beta", choices=["alpha", "beta", "stable"])
    ap.add_argument("--models-file", default="models.json")
    ap.add_argument("--emit-entry", default="", help="Write just the generated model JSON object to this file")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    models_path = Path(args.models_file)
    doc = json.loads(models_path.read_text(encoding="utf-8"))

    arch, is_vision, is_moe = map_architecture(cfg)
    text_cfg = cfg.get("text_config") or cfg
    ctx_len = max(512, int(text_cfg.get("max_position_embeddings") or 8192))
    kernel_mode = plan["kernel_mode"]
    key = plan["model_key"]

    modalities = ["text", "image"] if is_vision else ["text"]
    estimates = compute_estimates(manifest, cfg, kernel_mode, is_moe)

    new_entry = {
        "key": key,
        "friendly_name": plan["friendly_name"],
        "status": args.status,
        "hf_id": plan["hf_model"],
        "revision": "main",
        "architecture": arch,
        "modalities": modalities,
        "capabilities": {
            "text": True,
            "vision": is_vision,
            "audio": False,
            "moe": is_moe,
            "verified": True,
        },
        "verification": {
            "protocol": "latent0-ss/3",
            "required": True,
            "components": ["language_decoder", "attention", "mlp"],
        },
        "cdn_path": f"models/{key}",
        "kernel": {
            "mode": kernel_mode,
            "i32_weights": False,
            "payload_hash": "blake3",
            "context_length": ctx_len,
            "draft_model_key": None,
        },
        "scheduler_estimates": estimates,
    }

    models = doc["models"]
    updated = False
    for idx, existing in enumerate(models):
        if existing.get("key") == key or existing.get("hf_id") == plan["hf_model"]:
            # Preserve curated fields like draft_model_key and promoted status if updating an existing entry
            new_entry["kernel"]["draft_model_key"] = existing.get("kernel", {}).get("draft_model_key")
            if existing.get("status") == "stable" and args.status == "beta":
                new_entry["status"] = "stable"
            models[idx] = new_entry
            updated = True
            break

    if not updated:
        models.append(new_entry)

    models_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if args.emit_entry:
        Path(args.emit_entry).write_text(json.dumps(new_entry, indent=2) + "\n", encoding="utf-8")
    action = "Updated" if updated else "Added"
    print(f"{action} model '{key}' ({plan['hf_model']}) in {models_path}")

    res = subprocess.run([sys.executable, "scripts/validate-catalog.py"], check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
