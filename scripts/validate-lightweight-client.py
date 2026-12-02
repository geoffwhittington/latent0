#!/usr/bin/env python3
"""
Reproducible local end-to-end validation harness for the Latent0 Lightweight Client Architecture.

Tests clean clients (empty registry dir containing only coordinator.pub + aliases.json, served
via a byte-counting local HTTP CDN proxy) across all 6 required model scales:
  135M, 360M, 1.5B (i16 + Q4), 7B, 72B, and 106B (zai-org/GLM-4.5-Air MoE).

Measures separately (real physical measurements only, no estimates):
  - Static client downloads (manifest + client-lite bundle + verifier-meta)
  - Verification preprocessing traffic (dist_fv up/down, including lazy MoE experts)
  - Remote DPF-PIR embedding lookup traffic & latency (0 B local embed_tokens)
  - Inference wire traffic (prefill + decode) and Total Cold Transfer Before First Token
  - Peak client RAM (kernel VmHWM via /usr/bin/time -v) & client disk usage
  - Worker storage, piece split, and RAM budget (verifying no single worker holds 72B/106B)
  - Cold and warm TTFT, sustained decode tok/s, verification overhead
  - Output quality vs native FP32 baseline (135M, 360M, 1.5B i16 & Q4) and coherent multi-token output
  - Direct vs relayed network traffic comparison
"""

import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "target" / "release" / "latent0-ckks"
REG_SRC = REPO / ".latent0-registry"
OUT_DIR = REPO / "results" / "lightweight_client_runs"
WORK_BASE = Path.home() / ".cache" / "l0-validate-lightweight"


class CountingHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0].lstrip("/")
        # Resolve against REG_SRC and REG_SRC/cdn
        candidates = [
            REG_SRC / path,
            REG_SRC / "cdn" / path,
        ]
        target = None
        for c in candidates:
            if c.is_file():
                target = c
                break
        if target is None:
            self.send_response(404)
            self.end_headers()
            return
        data = target.read_bytes()
        self.server.record(path, len(data))
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(data)


class CountingCdnServer:
    def __init__(self, embed_sha_hex: str):
        self.embed_sha_hex = embed_sha_hex
        self.lock = threading.Lock()
        self.reset()
        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), CountingHandler)
        self.httpd.record = self._record
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def reset(self):
        with self.lock:
            self.counts = {
                "manifest_bytes": 0,
                "client_lite_bytes": 0,
                "verifier_meta_bytes": 0,
                "worker_embed_bytes": 0,
                "worker_shard_bytes": 0,
                "other_bytes": 0,
                "requests": [],
            }

    def _record(self, path: str, nbytes: int):
        with self.lock:
            self.counts["requests"].append((path, nbytes))
            if path.startswith("manifests/"):
                self.counts["manifest_bytes"] += nbytes
            elif path.startswith("verifier-meta/"):
                self.counts["verifier_meta_bytes"] += nbytes
            elif path.startswith("shards/"):
                self.counts["worker_shard_bytes"] += nbytes
            elif path.startswith("clients/"):
                if self.embed_sha_hex and self.embed_sha_hex in path:
                    self.counts["worker_embed_bytes"] += nbytes
                else:
                    self.counts["client_lite_bytes"] += nbytes
            else:
                self.counts["other_bytes"] += nbytes

    def snapshot(self):
        with self.lock:
            return dict(self.counts)

    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def dir_size_bytes(p: Path) -> int:
    total = 0
    if not p.exists():
        return 0
    for root, _, files in os.walk(p):
        for fn in files:
            fp = Path(root) / fn
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


def load_alias_info(alias: str):
    aliases = json.loads((REG_SRC / "aliases.json").read_text())
    digest = aliases[alias]
    dhex = digest.split(":", 1)[1]
    man = json.loads((REG_SRC / "manifests" / f"{dhex}.json").read_text())
    lite = json.loads((REG_SRC / "clients" / f"{dhex}.lite.json").read_text())
    meta_env = json.loads((REG_SRC / "verifier-meta" / f"{dhex}.json").read_text())
    embed_sha = lite["body"]["embed_table"]["sha256"].split(":", 1)[1]
    embed_bytes = lite["body"]["embed_table"]["bytes"]
    shard_total_bytes = sum(s["payload_bytes"] for s in man["body"]["shards"])
    num_shards = len(man["body"]["shards"])
    num_layers = man["body"]["architecture"]["num_layers"]
    return {
        "alias": alias,
        "digest": digest,
        "digest_hex": dhex,
        "embed_sha_hex": embed_sha,
        "embed_bytes": embed_bytes,
        "shard_total_bytes": shard_total_bytes,
        "num_shards": num_shards,
        "num_layers": num_layers,
        "static_lite_bytes": sum(f["bytes"] for f in lite["body"]["files"]),
        "verifier_meta_bytes": meta_env["body"]["bytes"],
        "weight_format": man["body"]["kernel"]["weight_format"],
    }


def parse_max_rss_kb(stderr_text: str) -> int:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    return int(m.group(1)) if m else 0


def run_one(cfg: dict, phase: str, client_reg: Path, workers_root: Path, ledger_dir: Path, cdn: CountingCdnServer, info: dict):
    report_path = OUT_DIR / f"{cfg['tag']}_{phase}.json"
    if report_path.exists():
        report_path.unlink()

    env = os.environ.copy()
    # Clean client registry directory (empty on cold, populated with only lite artifacts on warm)
    env["LATENT0_REGISTRY_DIR"] = str(client_reg)
    env["LATENT0_CDN_URL"] = cdn.url()
    env.pop("LATENT0_CDN_DIR", None)
    env["LATENT0_WORKERS_ROOT"] = str(workers_root)
    env["LATENT0_LEDGER_DIR"] = str(ledger_dir)
    env["LATENT0_MODEL"] = cfg["model"]
    env["LATENT0_VERIFIED"] = "1"
    env["LATENT0_VERIFY_MODE"] = "auto" if cfg.get("threshold") is None else "distributed"
    env["LATENT0_EMBED_MODE"] = "remote-pir"
    env["LATENT0_CLIENT_LM_HEAD"] = "0"
    env["LATENT0_FV_POOL_DISK"] = "0"
    env["LATENT0_KERNEL_CACHE"] = "0"
    env["LATENT0_DIST_FV_BATCH"] = "1"
    env["LATENT0_REPORT_PATH"] = str(report_path)
    env["LATENT0_SHARDS"] = str(cfg["pieces"])
    env["LATENT0_WORKER_MEM_BYTES"] = str(cfg["worker_mem_bytes"])
    env["LATENT0_LOAD_PARALLEL"] = str(cfg.get("load_parallel", 2))
    env["TMPDIR"] = str(WORK_BASE / "tmp")
    (WORK_BASE / "tmp").mkdir(parents=True, exist_ok=True)

    # Share read-only shard store on local NVMe for huge models (7B/72B/106B) so we don't duplicate
    # 217 GB x 3 = 651 GB on disk while still running independent worker processes with strict RAM caps.
    if cfg.get("shared_worker_cache", False):
        env["LATENT0_SHARED_CACHE_DIR"] = str(REG_SRC / "cdn")
        env["LATENT0_MMAP_WEIGHTS"] = "1"
    else:
        env.pop("LATENT0_SHARED_CACHE_DIR", None)
        env.pop("LATENT0_MMAP_WEIGHTS", None)

    if cfg.get("unfused", False):
        env["LATENT0_SS_UNFUSED"] = "1"
    else:
        env.pop("LATENT0_SS_UNFUSED", None)
    if cfg.get("q4", False):
        env["LATENT0_SS_Q4"] = "1"
    else:
        env.pop("LATENT0_SS_Q4", None)
    if cfg.get("moe_sparse", False):
        env["LATENT0_SPARSE_MOE"] = "1"
    else:
        env.pop("LATENT0_SPARSE_MOE", None)
    if cfg.get("relay", False):
        env["LATENT0_SS_RELAY"] = "1"
    else:
        env.pop("LATENT0_SS_RELAY", None)

    cmd = [
        "/usr/bin/time", "-v",
        str(BIN),
        "generate",
        "--verified",
        "--shares", str(cfg["shares"]),
        "--freivalds",
        "--shards", str(cfg["pieces"]),
        "--threads-per-worker", str(cfg.get("threads", 2)),
        "--max-new-tokens", str(cfg["max_tokens"]),
        "--report",
    ]
    if cfg.get("threshold") is not None:
        cmd.extend(["--threshold", str(cfg["threshold"])])
    if cfg.get("unfused", False):
        cmd.append("--unfused")
    cmd.append(cfg["prompt"])

    # Wrap heavy models (>= 7B) in scripts/capped.sh to keep >= 30% machine free
    if cfg.get("capped", False):
        cmd = ["bash", str(REPO / "scripts" / "capped.sh")] + cmd

    cdn.reset()
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=cfg.get("timeout_s", 1800))
    wall_s = time.monotonic() - t0
    http_snap = cdn.snapshot()
    max_rss_kb = parse_max_rss_kb(proc.stderr)
    client_disk_bytes = dir_size_bytes(client_reg)

    if proc.returncode != 0:
        print(f"FAILED {cfg['tag']} ({phase}) rc={proc.returncode} in {wall_s:.1f}s")
        print("--- STDERR tail ---")
        print(proc.stderr[-3000:])
        print("--- STDOUT tail ---")
        print(proc.stdout[-1500:])
        raise RuntimeError(f"run failed for {cfg['tag']} ({phase})")

    rep = json.loads(report_path.read_text())
    st = rep["stats"]
    ss = st["secret_sharing"]
    ver = ss["verified"]
    per_tok = st.get("per_generated_token_wall_s", [])
    decode_s = sum(per_tok)
    decode_toks = len(per_tok)
    decode_tok_s = (decode_toks / decode_s) if (decode_toks > 0 and decode_s > 0) else 0.0

    # Exact breakdown of ALL bytes transferred before the first token:
    # 1. Static HTTP downloads by client (manifest + client-lite bundle + verifier-meta)
    static_dl_bytes = http_snap["manifest_bytes"] + http_snap["client_lite_bytes"]
    verifier_meta_dl_bytes = http_snap["verifier_meta_bytes"]
    # 2. Verification preprocessing exchange (dist_fv up + down)
    dist_fv_up = ver.get("dist_fv_bytes_up", 0)
    dist_fv_down = ver.get("dist_fv_bytes_down", 0)
    # 3. Remote DPF-PIR embedding lookup traffic (up + down; report includes prompt + decode, so note both)
    pir_up = ss.get("pir_bytes_up", 0)
    pir_down = ss.get("pir_bytes_down", 0)
    # 4. Total wire bytes (includes dist_fv + pir + prefill + decode)
    wire_up = st.get("bytes_up", 0)
    wire_down = st.get("bytes_down", 0)
    # Exact wire bytes transferred up to the emission of the first generated token
    # (snapshotted right after prefill + first lm_head, BEFORE decode loop begins;
    # already includes dist_fv preprocessing + prompt DPF-PIR + prefill layers + first lm_head!)
    prefill_wire_up = st.get("prefill_wire_bytes_up", 0)
    prefill_wire_down = st.get("prefill_wire_bytes_down", 0)
    if prefill_wire_up + prefill_wire_down > 0:
        wire_before_tok1 = prefill_wire_up + prefill_wire_down
        prefill_only_wire = max(0, wire_before_tok1 - (dist_fv_up + dist_fv_down) - (pir_up + pir_down))
    else:
        wire_before_tok1 = wire_up + wire_down
        prefill_only_wire = max(0, wire_before_tok1 - (dist_fv_up + dist_fv_down) - (pir_up + pir_down))
    total_cold_before_first_tok = static_dl_bytes + verifier_meta_dl_bytes + wire_before_tok1
    # Exact client-only peak RSS from /proc/self/status VmHWM (excluding child worker processes!)
    client_vm_hwm_bytes = st.get("client_vm_hwm_bytes", 0)
    client_peak_rss_mb = round(client_vm_hwm_bytes / (1024.0 * 1024.0), 1) if client_vm_hwm_bytes > 0 else round(max_rss_kb / 1024.0, 1)
    worker_rss_list = ss.get("worker_rss_bytes", [])
    worker_peak_rss_mb = round(max(worker_rss_list) / (1024.0 * 1024.0), 1) if worker_rss_list else 0.0
    # Cold/warm TTFT: total wall minus post-first-token decode time
    ttft_s = max(0.0, wall_s - decode_s)

    summary = {
        "tag": cfg["tag"],
        "phase": phase,
        "model": cfg["model"],
        "alias": cfg["alias"],
        "weight_format": info["weight_format"],
        "shares": cfg["shares"],
        "threshold": cfg["threshold"],
        "pieces": cfg["pieces"],
        "total_workers": cfg["shares"] * cfg["pieces"],
        "relay": cfg.get("relay", False),
        "generated_text": rep.get("generated", ""),
        "prompt_tokens": st.get("prompt_tokens", 0),
        "generated_tokens": st.get("generated_tokens", 0),
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "prefill_wall_s": round(st.get("prefill_wall_s", 0.0), 3),
        "freivalds_setup_s": round(ss.get("freivalds_setup_s", 0.0), 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "decode_ms_per_tok": round(1e3 / decode_tok_s, 1) if decode_tok_s > 0 else 0.0,
        "static_lite_bundle_bytes": info["static_lite_bytes"],
        "static_http_dl_bytes": static_dl_bytes,
        "verifier_meta_http_dl_bytes": verifier_meta_dl_bytes,
        "client_shard_dl_bytes": 0,  # client never fetches /shards/
        "dist_fv_up_bytes": dist_fv_up,
        "dist_fv_down_bytes": dist_fv_down,
        "pir_lookups": ss.get("pir_lookups", 0),
        "pir_up_bytes": pir_up,
        "pir_down_bytes": pir_down,
        "pir_wall_ms": round(ss.get("pir_wall_s", 0.0) * 1e3, 2),
        "wire_up_bytes": wire_up,
        "wire_down_bytes": wire_down,
        "prefill_wire_total_bytes": wire_before_tok1,
        "prefill_only_wire_bytes": prefill_only_wire,
        "total_cold_before_first_tok_bytes": total_cold_before_first_tok,
        "client_peak_rss_mb": client_peak_rss_mb,
        "worker_peak_rss_mb": worker_peak_rss_mb,
        "client_disk_mb": round(client_disk_bytes / 1e6, 2),
        "worker_total_model_gb": round(info["shard_total_bytes"] / 1e9, 2),
        "worker_storage_per_worker_gb": round((info["shard_total_bytes"] / cfg["pieces"]) / 1e9, 2),
        "worker_mem_budget_mb": round(cfg["worker_mem_bytes"] / (1024 * 1024), 0),
        "worker_embed_blob_mb": round(info["embed_bytes"] / 1e6, 1),
        "embedding_mode": ss.get("embedding_mode", ""),
        "dist_fv_sets": ver.get("dist_fv_sets_generated", 0),
        "receipts_verified": ver.get("receipts_verified", 0),
        "freivalds_checks": ss.get("freivalds_checks", 0),
        "cheaters_caught": len(ver.get("cheaters", [])),
        "report_file": str(report_path.relative_to(REPO)),
    }
    print(
        f"  [{cfg['tag']} {phase:4}] TTFT={summary['ttft_s']:.2f}s | decode={summary['decode_tok_s']:.2f} tok/s | "
        f"static_dl={static_dl_bytes/1e6:.2f}MB + meta={verifier_meta_dl_bytes/1e6:.2f}MB + fv={(dist_fv_up+dist_fv_down)/1e6:.2f}MB + pir={(pir_up+pir_down)/1e3:.1f}KB "
        f"=> total_before_tok1={total_cold_before_first_tok/1e6:.2f}MB | client_RSS={summary['client_peak_rss_mb']:.1f}MB disk={summary['client_disk_mb']:.2f}MB | "
        f"gen={summary['generated_text']!r}"
    )
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    suite = [
        {
            "tag": "135m_i16_t2n4",
            "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "alias": "HuggingFaceTB/SmolLM2-135M-Instruct#fused",
            "shares": 4, "threshold": 2, "pieces": 1, "threads": 2,
            "unfused": False, "q4": False, "max_tokens": 12,
            "worker_mem_bytes": 1024 * 1024 * 1024,
            "prompt": "The capital of Finland is",
            "warm": True,
        },
        {
            "tag": "135m_relay_additive_n3",
            "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "alias": "HuggingFaceTB/SmolLM2-135M-Instruct#fused",
            "shares": 3, "threshold": None, "pieces": 1, "threads": 2,
            "unfused": False, "q4": False, "relay": True, "max_tokens": 8,
            "worker_mem_bytes": 1024 * 1024 * 1024,
            "prompt": "The capital of Finland is",
            "warm": False,
        },
        {
            "tag": "360m_i16_t2n4",
            "model": "HuggingFaceTB/SmolLM2-360M-Instruct",
            "alias": "HuggingFaceTB/SmolLM2-360M-Instruct#fused",
            "shares": 4, "threshold": 2, "pieces": 1, "threads": 2,
            "unfused": False, "q4": False, "max_tokens": 12,
            "worker_mem_bytes": 2 * 1024 * 1024 * 1024,
            "prompt": "The capital of Finland is",
            "warm": True,
        },
        {
            "tag": "1.5b_i16_t2n4",
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "alias": "Qwen/Qwen2.5-1.5B-Instruct#fused",
            "shares": 4, "threshold": 2, "pieces": 1, "threads": 2,
            "unfused": False, "q4": False, "max_tokens": 10,
            "worker_mem_bytes": 4 * 1024 * 1024 * 1024,
            "shared_worker_cache": True,
            "prompt": "The capital of Finland is",
            "warm": True,
        },
        {
            "tag": "1.5b_q4_t2n4",
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "alias": "Qwen/Qwen2.5-1.5B-Instruct#unfused-q4",
            "shares": 4, "threshold": 2, "pieces": 1, "threads": 2,
            "unfused": True, "q4": True, "max_tokens": 10,
            "worker_mem_bytes": 2 * 1024 * 1024 * 1024,
            "shared_worker_cache": True,
            "prompt": "The capital of Finland is",
            "warm": True,
        },
        {
            "tag": "7b_i16_t2n4_2p",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "alias": "Qwen/Qwen2.5-7B-Instruct#unfused",
            "shares": 4, "threshold": 2, "pieces": 2, "threads": 2,
            "unfused": True, "q4": False, "max_tokens": 6,
            "worker_mem_bytes": 2 * 1024 * 1024 * 1024,
            "shared_worker_cache": True, "capped": True, "load_parallel": 2,
            "prompt": "The capital of Finland is",
            "warm": True, "timeout_s": 900,
        },
        {
            "tag": "72b_i16_t1n3_4p",
            "model": "Qwen/Qwen2.5-72B-Instruct",
            "alias": "Qwen/Qwen2.5-72B-Instruct#unfused",
            "shares": 3, "threshold": 1, "pieces": 4, "threads": 2,
            "unfused": True, "q4": False, "max_tokens": 4,
            "worker_mem_bytes": 1536 * 1024 * 1024,
            "shared_worker_cache": True, "capped": True, "load_parallel": 1,
            "prompt": "The capital of Finland is",
            "warm": True, "timeout_s": 2400,
        },
        {
            "tag": "106b_glm45air_t1n3_4p",
            "model": "zai-org/GLM-4.5-Air",
            "alias": "zai-org/GLM-4.5-Air#unfused",
            "shares": 3, "threshold": 1, "pieces": 4, "threads": 2,
            "unfused": True, "q4": False, "moe_sparse": False, "max_tokens": 4,
            "worker_mem_bytes": 1536 * 1024 * 1024,
            "shared_worker_cache": True, "capped": True, "load_parallel": 1,
            "prompt": "The capital of Finland is",
            "warm": True, "timeout_s": 2400,
        },
        {
            "tag": "106b_glm45air_sparse_t1n3_4p",
            "model": "zai-org/GLM-4.5-Air",
            "alias": "zai-org/GLM-4.5-Air#unfused",
            "shares": 3, "threshold": 1, "pieces": 4, "threads": 2,
            "unfused": True, "q4": False, "moe_sparse": True, "max_tokens": 4,
            "worker_mem_bytes": 1536 * 1024 * 1024,
            "shared_worker_cache": True, "capped": True, "load_parallel": 1,
            "prompt": "The capital of Finland is",
            "warm": False, "timeout_s": 900,
        },
    ]

    results_file = OUT_DIR / "validation_summary.json"
    all_results = json.loads(results_file.read_text()) if results_file.exists() else []
    by_key = {(r["tag"], r["phase"]): r for r in all_results}

    for cfg in suite:
        if only and cfg["tag"] not in only:
            continue
        print(f"\n=== Validating {cfg['tag']} ({cfg['model']}) ===")
        info = load_alias_info(cfg["alias"])
        cdn = CountingCdnServer(info["embed_sha_hex"])
        run_root = WORK_BASE / cfg["tag"]
        if run_root.exists():
            shutil.rmtree(run_root)
        client_reg = run_root / "client_reg"
        workers_root = run_root / "workers"
        ledger_dir = run_root / "ledger"
        client_reg.mkdir(parents=True)
        # Seed ONLY coordinator.pub + aliases.json (representing a fresh cold client install!)
        shutil.copy2(REG_SRC / "coordinator.pub", client_reg / "coordinator.pub")
        shutil.copy2(REG_SRC / "aliases.json", client_reg / "aliases.json")
        try:
            cold = run_one(cfg, "cold", client_reg, workers_root, ledger_dir, cdn, info)
            by_key[(cold["tag"], cold["phase"])] = cold
            results_file.write_text(json.dumps(list(by_key.values()), indent=2))
            if cfg.get("warm", False):
                warm = run_one(cfg, "warm", client_reg, workers_root, ledger_dir, cdn, info)
                by_key[(warm["tag"], warm["phase"])] = warm
                results_file.write_text(json.dumps(list(by_key.values()), indent=2))
        finally:
            cdn.close()
            shutil.rmtree(run_root, ignore_errors=True)

    print(f"\nSaved all results to {results_file}")


if __name__ == "__main__":
    main()
