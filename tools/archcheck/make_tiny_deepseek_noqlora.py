#!/usr/bin/env python3
"""Build latent0-test/tiny-deepseek-v2-noqlora in the local HF cache: a tiny random deepseek_v2 with
q_lora_rank=None (the DeepSeek-V2-Lite layout) for hf_compare.py and research/tasks/arch-deepseekv2-noqlora-tiny.json.
Needs torch + transformers. Use HF_HUB_OFFLINE=1 with hf_compare.py (the repo exists only locally)."""
import json, os, shutil, sys, torch
from huggingface_hub import snapshot_download
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, AutoTokenizer
src = snapshot_download("yujiepan/deepseek-v2-tiny-random")
raw = json.load(open(os.path.join(src, "config.json")))
for k in ["auto_map", "architectures", "transformers_version"]: raw.pop(k, None)
raw["q_lora_rank"] = None
raw["n_group"] = 1; raw["topk_group"] = 1; raw["topk_method"] = "greedy"
cfg = DeepseekV2Config(**raw)
torch.manual_seed(7)
m = DeepseekV2ForCausalLM(cfg)
with torch.no_grad():
    for p in m.parameters(): p.normal_(0, 0.5 if p.dim() > 1 else 0.1)
name = "models--latent0-test--tiny-deepseek-v2-noqlora"
root = os.path.expanduser(f"~/.cache/huggingface/hub/{name}")
snap = os.path.join(root, "snapshots", "0" * 40)
shutil.rmtree(root, ignore_errors=True); os.makedirs(snap)
m.save_pretrained(snap, safe_serialization=True)
AutoTokenizer.from_pretrained(src).save_pretrained(snap)
os.makedirs(os.path.join(root, "refs")); open(os.path.join(root, "refs", "main"), "w").write("0" * 40)
from safetensors import safe_open
with safe_open(os.path.join(snap, "model.safetensors"), "pt") as f:
    print(sorted(k for k in f.keys() if "layers.1." in k)[:12])
print(json.load(open(os.path.join(snap, "config.json")))["q_lora_rank"])
