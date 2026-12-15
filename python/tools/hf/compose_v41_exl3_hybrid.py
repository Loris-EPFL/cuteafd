#!/usr/bin/env python3
"""Compose a hybrid DeepSeek V4.1 Flash checkpoint: EXL3 routed experts + official native tensors.

The routed experts of backbone layers come from an EXL3 publication (e.g. Mia-AiLab's 2.9 bpw
MUL1 pack); every other tensor (attention, shared experts, router, head, draft, vision, Engram
projections) keeps the official FP8/BF16 representation, the same split cuteafd already uses
for V4 Pro. The output is a Hugging Face style snapshot:

  <hub-dir>/models--<model-id with -- for />/snapshots/<rev>/
    config.json                      official config + quantization_config {"quant_method":"exl3",...}
    model.safetensors.index.json     composite weight_map (see below)
    model-dense-NNNNN-of-MMMMM.safetensors   official non-routed tensors (coordinator role only)
    model-00047-of-00048.safetensors, model-00048-of-00048.safetensors   Engram tables (coordinator)
    mia-NNNNN-of-00039.safetensors   EXL3 expert shards: real files (spark role) or sparse
                                     stubs with real headers plus real .mul1/.suh/.svh bytes
                                     (coordinator role)

<rev> is the sha1 of the index bytes, so identical inputs give an identical revision.
Sources are read through byte-range readers: a local directory, an ssh target, or the
Hugging Face hub; nothing larger than one tensor is held in memory.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cuteafd_runtime.exl3_tiers import (  # noqa: E402
    K25, tier_from_bits_per_weight, tier_from_trellis_last_dim,
)

ROUTED = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)$")
EXL3_EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(trellis|suh|svh|mul1)$")
ENGRAM = re.compile(r"^layers\.\d+\.engram\.embed\.(weight|scale)$")
MARKER_SUFFIXES = (".mul1", ".suh", ".svh")
DENSE_SHARD_BYTES = 4 << 30


class LocalReader:
    def __init__(self, root):
        self.root = Path(root)

    def read(self, name, off, n):
        with open(self.root / name, "rb") as f:
            f.seek(off)
            data = f.read(n)
        if len(data) != n:
            raise IOError(f"short read {name}@{off}+{n}")
        return data

    def size(self, name):
        return (self.root / name).stat().st_size


class SshReader:
    def __init__(self, target, root):
        self.target, self.root = target, root.rstrip("/")

    def read(self, name, off, n):
        cmd = f"dd if={self.root}/{name} iflag=skip_bytes,count_bytes skip={off} count={n} status=none bs=1M"
        data = subprocess.run(["ssh", self.target, cmd], capture_output=True, check=True).stdout
        if len(data) != n:
            raise IOError(f"short ssh read {name}@{off}+{n}: {len(data)}")
        return data

    def size(self, name):
        out = subprocess.run(["ssh", self.target, f"stat -L -c %s {self.root}/{name}"], capture_output=True,
                             check=True, text=True).stdout
        return int(out.strip())


REMOTE_MANY = (
    "import sys\n"
    "f = open(sys.argv[1], 'rb')\n"
    "w = sys.stdout.buffer\n"
    "for line in sys.stdin:\n"
    "    off, n = map(int, line.split())\n"
    "    f.seek(off)\n"
    "    w.write(f.read(n))\n"
)


def read_many(reader, name, ranges):
    """Bytes of each (offset, length) range, concatenated in order."""
    if isinstance(reader, SshReader):
        stdin = "".join(f"{o} {n}\n" for o, n in ranges).encode()
        remote = f"python3 -c {shlex.quote(REMOTE_MANY)} {shlex.quote(reader.root + '/' + name)}"
        out = subprocess.run(["ssh", reader.target, remote], input=stdin, capture_output=True, check=True).stdout
        if len(out) != sum(n for _, n in ranges):
            raise IOError(f"short ssh multi-read {name}")
        return out
    return b"".join(reader.read(name, o, n) for o, n in ranges)


class HubReader:
    def __init__(self, repo, rev):
        self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"

    def read(self, name, off, n):
        last = None
        for _ in range(6):
            try:
                req = urllib.request.Request(self.base + name, headers={"Range": f"bytes={off}-{off + n - 1}"})
                data = urllib.request.urlopen(req, timeout=120).read()
                if len(data) == n:
                    return data
            except Exception as exc:  # retry transient hub errors
                last = exc
        raise IOError(f"hub read failed {name}@{off}+{n}: {last}")

    def size(self, name):
        req = urllib.request.Request(self.base + name, method="HEAD")
        return int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])


def make_reader(spec, hub_repo=None, hub_rev=None):
    if spec and spec.startswith("ssh://"):
        target, _, path = spec[len("ssh://"):].partition("/")
        return SshReader(target, "/" + path)
    if spec:
        return LocalReader(spec)
    return HubReader(hub_repo, hub_rev)


def read_header(reader, name):
    (hlen,) = struct.unpack("<Q", reader.read(name, 0, 8))
    raw = reader.read(name, 8, hlen)
    return 8 + hlen, json.loads(raw), raw


def tensors_of(header):
    return {k: v for k, v in header.items() if k != "__metadata__"}


def shard_size(entries):
    """Byte size write_safetensors gives a shard of `entries`."""
    header, off = {}, 0
    for name, dtype, shape, nbytes, _ in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    return 8 + len(raw) + (-len(raw) % 8) + off


def write_safetensors(path, entries, fetch):
    """entries: [(name, dtype, shape, nbytes, source_token)]; fetch(token, nbytes) -> bytes."""
    header, off = {}, 0
    for name, dtype, shape, nbytes, _ in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = str(path) + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for name, _, _, nbytes, token in entries:
            data = fetch(token, nbytes)
            assert len(data) == nbytes, name
            f.write(data)
    os.replace(tmp, path)


def link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    src = os.path.realpath(src)  # a hub snapshot entry is a relative symlink into blobs/
    try:
        os.link(src, dst)
    except OSError:
        os.symlink(os.path.abspath(src), dst)


def compose(a):
    official = make_reader(a.official_dir, a.official_repo, a.official_rev)
    mia = make_reader(a.mia_source)
    cfg = json.loads(official.read("config.json", 0, official.size("config.json")))
    text = cfg.get("text_config", cfg)
    layers = int(text["num_hidden_layers"])
    off_index = json.loads(official.read("model.safetensors.index.json", 0, official.size("model.safetensors.index.json")))
    mia_index = json.loads(mia.read("model.safetensors.index.json", 0, mia.size("model.safetensors.index.json")))

    # The Engram shards (embedding tables plus their small projections) are used whole.
    engram_shards = {shard for name, shard in off_index["weight_map"].items() if ENGRAM.match(name)}
    weight_map, dense_names, engram_names = {}, [], []
    for name, shard in off_index["weight_map"].items():
        m = ROUTED.match(name)
        if m and int(m.group(1)) < layers:
            continue
        if shard in engram_shards:
            engram_names.append(name)
            weight_map[name] = shard
        else:
            dense_names.append(name)
    dense_shards = [[]]
    sizes = {}
    off_headers = {}
    for shard in sorted(set(off_index["weight_map"][n] for n in dense_names)):
        off_headers[shard] = read_header(official, shard)
    size = 0
    for name in sorted(dense_names):
        shard = off_index["weight_map"][name]
        meta = tensors_of(off_headers[shard][1])[name]
        nbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        if size and size + nbytes > DENSE_SHARD_BYTES:
            dense_shards.append([])
            size = 0
        dense_shards[-1].append((name, meta["dtype"], meta["shape"], nbytes, (shard, meta["data_offsets"][0])))
        size += nbytes
    dense_files = {}
    for i, entries in enumerate(dense_shards, 1):
        fname = f"model-dense-{i:05d}-of-{len(dense_shards):05d}.safetensors"
        dense_files[fname] = entries
        for e in entries:
            weight_map[e[0]] = fname
    mia_names = {}
    for name, shard in mia_index["weight_map"].items():
        m = EXL3_EXPERT.match(name)
        if m and int(m.group(1)) < layers:
            mia_names[name] = shard
            weight_map[name] = shard.replace("model-", "mia-", 1)
    experts = int(text["n_routed_experts"])
    expected = 4 * 3 * experts * layers
    if len(mia_names) != expected:
        raise SystemExit(f"Mia index has {len(mia_names)} backbone EXL3 tensors, expected {expected}")

    # The EXL3 publication's quantization_config.json (per-module storage map) rides along; the
    # config.json block is its compact form, which the loader checks key for key.
    quant_json = mia.read("quantization_config.json", 0, mia.size("quantization_config.json"))
    quant = json.loads(quant_json)
    if quant.get("quant_method") != "exl3":
        raise SystemExit("Mia quantization_config.json is not exl3")
    # The loader checks the per-module map against the snapshot's headers. A full-model publication also
    # maps attention, shared experts, indexers, head and MTP modules; the hybrid only carries the routed
    # backbone experts, so the map keeps exactly those.
    storage = quant.get("tensor_storage")
    keep_half_int = getattr(a, "keep_half_int", False)
    if keep_half_int and storage is None:
        raise SystemExit("--keep-half-int requires quantization_config.json tensor_storage")
    if storage is not None:
        keep = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.w[123]$")
        pruned = {k: v for k, v in storage.items() if (m := keep.match(k)) and int(m.group(1)) < layers}
        if keep_half_int:
            if len(pruned) != 3 * experts * layers:
                raise SystemExit(f"module map keeps {len(pruned)} routed experts, expected {3 * experts * layers}")
            declare_half_int_storage(mia, mia_names, pruned, keep, experts, layers)
            quant["tensor_storage"] = pruned
            quant_json = json.dumps(quant, separators=(",", ":")).encode()
        elif len(pruned) != len(storage):
            if len(pruned) != 3 * experts * layers:
                raise SystemExit(f"module map keeps {len(pruned)} routed experts, expected {3 * experts * layers}")
            quant["tensor_storage"] = pruned
            quant_json = json.dumps(quant, separators=(",", ":")).encode()
    cfg["quantization_config"] = {k: v for k, v in quant.items() if k != "tensor_storage"}
    cfg_bytes = json.dumps(cfg, indent=2, sort_keys=True).encode()
    index_bytes = json.dumps({"metadata": {"format": "cuteafd-v41-exl3-hybrid"}, "weight_map": dict(sorted(weight_map.items()))},
                             indent=1).encode()
    rev = hashlib.sha1(index_bytes + cfg_bytes + quant_json).hexdigest()
    out = Path(a.hub_dir) / f"models--{a.model_id.replace('/', '--')}" / "snapshots" / rev
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_bytes(cfg_bytes)
    (out / "model.safetensors.index.json").write_bytes(index_bytes)
    (out / "quantization_config.json").write_bytes(quant_json)
    for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        try:
            (out / fname).write_bytes(official.read(fname, 0, official.size(fname)))
        except Exception:
            pass
    # The serve path identifies the checkpoint from its own files: the model card's base_model chain
    # and the official encoding/encoding.py (its history and control-token rules differ per release).
    if a.official_repo:
        (out / "README.md").write_text(
            f"---\nbase_model: {a.official_repo}\nbase_model_relation: quantized\n---\n"
            f"Hybrid of {a.official_repo} native tensors and a routed-expert EXL3 pack.\n")
    try:
        (out / "encoding").mkdir(exist_ok=True)
        (out / "encoding" / "encoding.py").write_bytes(
            official.read("encoding/encoding.py", 0, official.size("encoding/encoding.py")))
    except Exception:
        pass

    mia_shards = sorted(set(mia_names.values()))
    if a.role == "spark":
        for shard in mia_shards:
            src = Path(a.mia_source) / shard
            link_or_copy(src, out / shard.replace("model-", "mia-", 1))
    else:
        for fname, entries in dense_files.items():
            path = out / fname
            if path.exists():
                continue
            reused = Path(a.reuse_dir) / fname if a.reuse_dir else None
            if reused and reused.exists() and reused.stat().st_size == shard_size(entries):
                link_or_copy(Path(a.reuse_dir) / fname, path)
                continue
            fetch = lambda tok, n: official.read(tok[0], off_headers[tok[0]][0] + tok[1], n)
            write_safetensors(path, entries, fetch)
        for shard in sorted(set(off_index["weight_map"][n] for n in engram_names)):
            src = Path(a.engram_dir) / shard
            link_or_copy(src, out / shard)
        for shard in mia_shards:
            build_stub(mia, shard, out / shard.replace("model-", "mia-", 1), set(mia_names))
    print(rev)
    return rev


def declare_half_int_storage(mia, mia_names, storage, module_pattern, experts, layers):
    """Keep native K2.5 shards and declare tier 25 for their storage entries.

    Every routed module's header tier (40 uint16 -> 25, only with .mul1) must
    match the storage map; the composer writes canonical integer tier 25 for
    K2.5 modules and requires at least one such module for --keep-half-int.
    """
    headers = {}

    def meta_for(module):
        name = module + ".trellis"
        shard = mia_names.get(name)
        if shard is None:
            raise SystemExit(f"routed module {module} has no trellis in the EXL3 index")
        if shard not in headers:
            headers[shard] = tensors_of(read_header(mia, shard)[1])
        meta = headers[shard].get(name)
        if not isinstance(meta, dict) or not isinstance(meta.get("shape"), list) or len(meta["shape"]) != 3:
            raise SystemExit(f"{shard} has no 3-D trellis header for {name}")
        return meta, shard

    layer_tiers = {}
    half_modules = 0
    for module, entry in storage.items():
        if not isinstance(entry, dict):
            raise SystemExit(f"storage entry for {module} is not an object")
        match = module_pattern.match(module)
        if match is None:
            raise SystemExit(f"storage entry {module} is not a routed expert projection")
        layer = int(match.group(1))
        meta, shard = meta_for(module)
        last_dim = meta["shape"][2]
        if not isinstance(last_dim, int):
            raise SystemExit(f"{shard} {module}.trellis shape {meta['shape']} has a non-integer last dimension")
        mul1 = (module + ".mul1") in mia_names
        try:
            tier = tier_from_trellis_last_dim(last_dim, mul1=mul1)
        except ValueError as error:
            raise SystemExit(f"{module}: {error}") from error
        if "bits_per_weight" not in entry:
            raise SystemExit(f"storage entry for {module} lacks bits_per_weight")
        try:
            declared = tier_from_bits_per_weight(entry["bits_per_weight"])
        except ValueError as error:
            raise SystemExit(f"storage entry for {module}: {error}") from error
        if declared != tier:
            raise SystemExit(
                f"storage entry for {module} declares bits_per_weight {entry['bits_per_weight']!r} "
                f"but its trellis header is tier {tier}"
            )
        layer_tiers.setdefault(layer, set()).add(tier)
        if tier == K25:
            entry["bits_per_weight"] = K25
            half_modules += 1
    nonuniform = {layer: sorted(tiers) for layer, tiers in layer_tiers.items() if len(tiers) > 1}
    if nonuniform:
        raise SystemExit(f"routed layer tiers are not uniform per layer: {nonuniform}")
    if half_modules == 0:
        raise SystemExit("--keep-half-int requires K2.5 (40-uint16 .mul1) routed trellis tensors")
    return half_modules


def build_stub(mia, shard, dest, wanted):
    if dest.exists():
        return
    base, header, raw = read_header(mia, shard)
    total = mia.size(shard)
    tmp = str(dest) + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", base - 8))
        f.write(raw)
        f.truncate(total)
        spans = sorted((base + meta["data_offsets"][0], meta["data_offsets"][1] - meta["data_offsets"][0])
                       for name, meta in tensors_of(header).items()
                       if name.endswith(MARKER_SUFFIXES) and name in wanted)
        merged = []
        for off, n in spans:
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1][1] += n
            else:
                merged.append([off, n])
        for lo in range(0, len(merged), 4096):
            chunk = merged[lo:lo + 4096]
            data = read_many(mia, shard, [(o, n) for o, n in chunk])
            pos = 0
            for off, n in chunk:
                f.seek(off)
                f.write(data[pos:pos + n])
                pos += n
    os.replace(tmp, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--role", choices=("coordinator", "spark"), required=True)
    p.add_argument("--model-id", default="local/DeepSeek-V4.1-Flash-1017-EXL3-MIA29-hybrid")
    p.add_argument("--hub-dir", required=True, help="HF_HOME/hub")
    p.add_argument("--mia-source", required=True, help="Mia snapshot dir, or ssh://user@host/abs/path")
    p.add_argument("--official-repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    p.add_argument("--official-rev", default="1bae0e1088993b9b82de08f59de5be5a34e42170")
    p.add_argument("--official-dir", help="local official snapshot (instead of the hub)")
    p.add_argument("--reuse-dir", help="earlier snapshot of the same official revision whose dense shards are reused when their size matches")
    p.add_argument("--engram-dir", help="directory with the official Engram shards (coordinator role)")
    p.add_argument("--keep-half-int", action="store_true",
                   help="Keep native K2.5 (40-uint16 .mul1) routed shards unconverted and declare tier 25 in the storage map")
    a = p.parse_args()
    if a.role == "coordinator" and not a.engram_dir:
        p.error("--engram-dir is required for the coordinator role")
    compose(a)


if __name__ == "__main__":
    main()
