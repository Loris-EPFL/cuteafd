#!/usr/bin/env python3
"""Re-encode half-integer (K=2.5, mul1) EXL3 routed-expert trellises to integer K (default 3).

Tile-domain only: unpack the 256 ring windows, decode them with the mul1 codebook, quantize those values at K
and pack. suh/svh/mul1 are copied unchanged, so the Hadamard/scale basis is identical and no Hessian is needed.
With --keep-half-int the input shard is kept byte-identical (native K2.5 path, no CUDA/exllamav3 needed);
only 40-uint16 .mul1 trellis tensors are accepted in that mode.
usage: exl3_half_to_int_experts.py SRC.safetensors DST.safetensors [--k 3] [--limit N] [--check] [--keep-half-int]
"""
import argparse, json, os, shutil, struct, sys, time

a = argparse.ArgumentParser()
a.add_argument("src"); a.add_argument("dst"); a.add_argument("--k", type=int, default=3)
a.add_argument("--limit", type=int, default=0, help="convert only the first N trellis tensors (test)")
a.add_argument("--check", action="store_true")
a.add_argument("--chunk", type=int, default=4096, help="tiles per quantize call")
a.add_argument("--keep-half-int", "--keep", dest="keep_half_int", action="store_true",
               help="keep native K2.5 (.mul1, 40-uint16) trellis tensors unchanged")
o = a.parse_args()


def _safetensors_header(path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hlen))


if o.keep_half_int:
    header = _safetensors_header(o.src)
    routed = [k for k in header if k.endswith(".trellis") and ".ffn.experts." in k and ".shared" not in k]
    if not routed:
        raise SystemExit(f"{o.src}: no routed expert trellis tensors")
    for key in routed:
        shape = header[key].get("shape")
        if not isinstance(shape, list) or len(shape) != 3 or shape[2] != 40:
            raise SystemExit(f"{key}: expected a K2.5 40-uint16 trellis, got shape {shape}")
        marker = key[:-len(".trellis")] + ".mul1"
        if marker not in header:
            raise SystemExit(f"{key}: K2.5 trellis requires the {marker} marker")
    if os.path.abspath(o.src) != os.path.abspath(o.dst):
        shutil.copyfile(o.src, o.dst)
    print(f"kept {len(routed)} K2.5 mul1 trellis tensors unchanged")
    sys.exit(0)

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import quantize_tiles, pack_trellis, frac_k, clear_temp_buffers

dev = torch.device("cuda:0")
KA, MASK = 2, 0xAAAA
QA = {"K": o.k, "mul1": True}


def decode_tiles(trellis, K):
    tk, tn, w = trellis.shape
    win = torch.zeros((tk, tn, 256), dtype=torch.int16, device=dev)
    if float(K).is_integer():
        ext.unpack_trellis(win, trellis.contiguous(), int(K))
    else:
        ext.unpack_trellis_frac(win, trellis.contiguous(), KA, MASK)
    val = torch.zeros((tk, tn, 256), dtype=torch.float, device=dev)
    ext.decode(win.reshape(-1, 256), val.reshape(-1, 256), False, True)
    return val


def convert(trellis):
    tk, tn, w = trellis.shape
    assert w == 40, w
    val = decode_tiles(trellis, 2.5)
    flat = val.reshape(-1, 256)
    outv = torch.empty_like(flat)
    outi = torch.empty((flat.shape[0], 256), dtype=torch.int16, device=dev)
    for s in range(0, flat.shape[0], o.chunk):
        q, idx = quantize_tiles(flat[s:s + o.chunk].contiguous(), QA)
        outv[s:s + o.chunk] = q; outi[s:s + o.chunk] = idx
    packed = pack_trellis(outi.reshape(tk, tn, 256), QA)
    return packed, val, outv.reshape(tk, tn, 256)


t0 = time.time()
tensors = {}
n = 0; nweights = 0; mse_sum = 0.0; pow_sum = 0.0; worst = 0.0
with safe_open(o.src, "pt", device="cpu") as f:
    keys = list(f.keys())
    sel = [k for k in keys if ".ffn.experts." in k and ".shared" not in k]
    for k in sel:
        t = f.get_tensor(k)
        if k.endswith(".trellis"):
            if o.limit and n >= o.limit:
                continue
            packed, val, newval = convert(t.to(dev))
            if o.check:
                # bit-exact pack/unpack round trip and the added error in the shared tile domain
                chk = decode_tiles(packed, 3)
                assert torch.equal(chk, newval), "pack/decode mismatch"
                d = (newval - val).float().pow(2).sum().item(); p = val.float().pow(2).sum().item()
                mse_sum += d; pow_sum += p; worst = max(worst, d / p)
            nweights += val.numel()
            tensors[k] = packed.cpu()
            n += 1
            if n % 24 == 0:
                el = time.time() - t0
                print(f"{n} tensors {nweights/1e9:.2f} Gweights {el:.0f}s {nweights/1e9/el:.3f} Gw/s", flush=True)
        else:
            if o.limit and not any(k.startswith(x.rsplit('.', 1)[0]) for x in tensors):
                continue
            tensors[k] = t
meta = {"format": "pt", "converted": "k2.5->k%d tile-domain re-encode" % o.k}
save_file(tensors, o.dst, metadata=meta)
el = time.time() - t0
print(f"done {n} trellis tensors, {nweights/1e9:.2f} Gweights in {el:.0f}s ({nweights/1e9/el:.3f} Gw/s)")
if o.check and pow_sum:
    print(f"added tile-domain relative error: mean {mse_sum/pow_sum:.5f} worst tensor {worst:.5f}")
