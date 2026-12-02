#!/usr/bin/env python3
"""Light zstd measurement on real registered W16 shards (docs/MB_SLICING.md).

Reads shard payloads named by a signed manifest from the registry CDN directory, groups them
by kind (plain kernel / fused product / lm_head), and runs the `zstd` CLI in single-thread
benchmark mode at several levels on (a) the raw payload and (b) a byte-plane split
(all low bytes, then all high bytes of every i16; the 4-byte per-row scale prefix keeps 2-byte
alignment). Also reports order-0 entropy bounds. No dependencies beyond python3 + zstd CLI.

Usage (run it niced; it is single-threaded):
  nice -n 19 python3 -I scripts/mb-slicing-zstd.py --registry .latent0-registry \
      --manifest <digest-hex> --pick 0:1,2,5,6 --pick fused:3,4,7,8 ... --out results/mb_slicing_runs/x.json
"""
import argparse, collections, json, math, os, re, subprocess, sys, tempfile, time
from array import array

LEVELS = [1, 3, 9, 19]
LINE = re.compile(r":\s+(\d+) ->\s+(\d+) \(x([\d.]+)\),\s+([\d.]+) MB/s,\s+([\d.]+) MB/s")


def zbench(paths, level):
    cmd = ["zstd", "-T1", f"-b{level}", "-i1", *paths]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    hits = LINE.findall(out.replace("\r", "\n"))
    if not hits:
        raise SystemExit(f"could not parse zstd output for {cmd}:\n{out}")
    src, dst, ratio, c, d = hits[-1]
    return {"level": level, "src_bytes": int(src), "dst_bytes": int(dst), "ratio": float(ratio),
            "compress_MBps": float(c), "decompress_MBps": float(d)}


def entropy_bits(counter, n):
    return -sum(v / n * math.log2(v / n) for v in counter.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--manifest", required=True, help="manifest digest hex")
    ap.add_argument("--pick", action="append", required=True, help="group:i,j,k (shard indices)")
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()
    levels = [int(x) for x in a.levels.split(",")]
    man = json.load(open(os.path.join(a.registry, "manifests", a.manifest + ".json")))
    body = man["body"]
    shards = body["shards"]
    tmp = tempfile.mkdtemp(dir=a.tmp)
    res = {"model": body["model"]["id"], "manifest": a.manifest, "kernel": body["kernel"],
           "zstd": subprocess.run(["zstd", "--version"], capture_output=True, text=True).stdout.strip(),
           "threads": 1, "groups": []}
    for pick in a.pick:
        name, idx = pick.split(":")
        idx = [int(i) for i in idx.split(",")]
        raw_paths, split_paths, ops, total = [], [], [], 0
        lo_c, hi_c, w_c, nw = collections.Counter(), collections.Counter(), collections.Counter(), 0
        for i in idx:
            s = shards[i]
            p = os.path.join(a.registry, "cdn", "shards", s["shard_digest"].split(":")[1])
            b = open(p, "rb").read()
            assert len(b) == s["payload_bytes"], p
            assert len(b) % 2 == 0
            raw_paths.append(p)
            ops.append(s["operation"])
            total += len(b)
            lo, hi = b[0::2], b[1::2]
            sp = os.path.join(tmp, f"{name}-{i}.split")
            with open(sp, "wb") as f:
                f.write(lo)
                f.write(hi)
            split_paths.append(sp)
            lo_c.update(lo)
            hi_c.update(hi)
            # 16-bit symbol entropy on the first 2M values of each shard (sample)
            w = array("h")
            w.frombytes(b[: 4 << 20])
            w_c.update(w)
            nw += len(w)
        g = {"group": name, "shard_indices": idx, "operations": ops, "bytes": total,
             "order0_entropy_bits": {"low_byte": round(entropy_bits(lo_c, total // 2), 3),
                                      "high_byte": round(entropy_bits(hi_c, total // 2), 3),
                                      "i16_sampled": round(entropy_bits(w_c, nw), 3)},
             "raw": [], "byte_split": []}
        g["order0_entropy_bits"]["i16_bound_ratio"] = round(16 / g["order0_entropy_bits"]["i16_sampled"], 3)
        for lv in levels:
            t = time.time()
            g["raw"].append(zbench(raw_paths, lv))
            g["byte_split"].append(zbench(split_paths, lv))
            print(name, lv, g["raw"][-1]["ratio"], g["byte_split"][-1]["ratio"], f"{time.time()-t:.0f}s", file=sys.stderr)
        res["groups"].append(g)
        for sp in split_paths:
            os.unlink(sp)
    os.rmdir(tmp)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({g["group"]: {"bytes": g["bytes"], "ent": g["order0_entropy_bits"],
                                  "raw": [(r["level"], r["ratio"], r["compress_MBps"], r["decompress_MBps"]) for r in g["raw"]],
                                  "split": [(r["level"], r["ratio"], r["compress_MBps"], r["decompress_MBps"]) for r in g["byte_split"]]}
                      for g in res["groups"]}, indent=1))


if __name__ == "__main__":
    main()
