#!/usr/bin/env python3
"""Architecture check: greedy tokens of the Hugging Face reference implementation vs latent0's
plaintext model (`latent0 reference` raw mode) for the same prompt. Tiny random-weight models make
any architectural difference visible within a few tokens.

  python tools/archcheck/hf_compare.py <hf model id> [prompt] [n_tokens]

Needs torch + transformers (CPU) in the Python environment. Exit 1 on a mismatch."""
import json, subprocess, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ours = json.loads(subprocess.check_output(["./latent0", "reference"], input=json.dumps({"model": model_id, "prompt": prompt, "max_tokens": n}).encode()))
tok = AutoTokenizer.from_pretrained(model_id)
kw = {}
cfg = __import__("transformers").AutoConfig.from_pretrained(model_id)
if getattr(cfg, "quantization_config", None) and (cfg.quantization_config.get("quant_method") if isinstance(cfg.quantization_config, dict) else getattr(cfg.quantization_config, "quant_method", None)) == "fp8":
    from transformers import FineGrainedFP8Config
    kw["quantization_config"] = FineGrainedFP8Config(dequantize=True)
m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, **kw)
m.eval()
ids = torch.tensor([ours["prompt_ids"]])
with torch.no_grad():
    out = m.generate(ids, max_new_tokens=n, do_sample=False, eos_token_id=None, pad_token_id=0)
hf = out[0, ids.shape[1]:].tolist()
same = hf[: len(ours["ids"])] == ours["ids"]
print(json.dumps({"model": model_id, "prompt_tokens": len(ours["prompt_ids"]), "hf": hf, "latent0": ours["ids"], "match": same}))
sys.exit(0 if same else 1)
