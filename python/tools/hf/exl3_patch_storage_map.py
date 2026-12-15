#!/usr/bin/env python3
"""Rewrite Mia's quantization_config.json for layers whose routed experts were re-encoded 2.5 -> K bits.
usage: patch_qc.py IN OUT [--k 3] [--layers 18-25]"""
import argparse, json, re
a = argparse.ArgumentParser()
a.add_argument("src"); a.add_argument("dst"); a.add_argument("--k", type=int, default=3); a.add_argument("--layers", default="18-25")
o = a.parse_args()
lo, hi = map(int, o.layers.split("-"))
q = json.load(open(o.src))
ts = q["tensor_storage"]
pat = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.w[123]$")
n = 0
for key, ent in ts.items():
    m = pat.match(key)
    if not m or not lo <= int(m.group(1)) <= hi:
        continue
    assert ent["bits_per_weight"] == 2.5, (key, ent["bits_per_weight"])
    ent["bits_per_weight"] = o.k
    t = ent["stored_tensors"][key + ".trellis"]
    assert t["shape"][2] == 40, t
    t["shape"][2] = 16 * o.k
    t["n_bytes"] = t["shape"][0] * t["shape"][1] * t["shape"][2] * 2
    n += 1
print("patched", n, "module entries")
assert n == (hi - lo + 1) * 384 * 3, n
with open(o.dst, "w") as f:
    json.dump(q, f, separators=(",", ":"))
