#!/usr/bin/env python3
"""Select a V4.1 hot-expert set and extract its real EXL3 bytes into a hot pack.

A hot pack is a small, self-contained directory the coordinator (and, for the
expert-map only, the Spark workers) reads at launch:

    <out>/hot-experts.json
    <out>/hot-LLL.safetensors      one file per selected backbone layer

Selection (either `--k` or `--gib`):
  * `--k N` keeps the N most-selected experts of every routed layer.
  * `--gib G` fills a whole-pack byte budget greedily by marginal Spark bytes
    saved per resident byte, so it mixes layers (K2 layers 18-22 are cheaper)
    and never wastes budget on a layer whose next expert is colder.
Counts come from the engine's routing histogram (`expert_usage`, flat
`layers*experts` row-selection counts, or a nested `[layers][experts]` array).
Resident bytes are the full-width EXL3 trellis of w1/w3/w2 (the 5090 holds the
whole expert); the Sparks each read their TP2 half, so the saved-bytes model is
half an expert per activation on each Spark.

Extraction reads only the chosen tensors' byte ranges: `.trellis` from the real
publication (normally `ssh://spark-lan/...`), and `.suh`/`.svh`/`.mul1` from the
desktop marker snapshot when one is given (it carries the real marker bytes and
sparse/zero trellis). Nothing larger than one tensor is held in memory, and the
tool never writes outside `--out`.

One command selects and fetches; `--select-only` writes only the JSON:
  python3 python/tools/hf/v41_hot_experts.py \\
      --counts runs/natural-expert-counts.json \\
      --source ssh://spark-lan<REAL_SNAPSHOT> \\
      --marker-source <desktop snapshot> \\
      --gib 4 --out ~/.cache/huggingface/hot/v41-k4
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compose_v41_exl3_hybrid import (  # noqa: E402  (sibling tool, byte-range readers)
    LocalReader, make_reader, read_header, read_many, tensors_of, write_safetensors,
)  # read_many batches one ssh leg per shard
from cuteafd_runtime.exl3_tiers import (  # noqa: E402
    K25, tier_from_trellis_last_dim,
)

SCHEMA = "cuteafd.v41-hot-experts.v1"
SUFFIXES = ("trellis", "suh", "svh", "mul1")
KINDS = {"w1": "gate", "w3": "up", "w2": "down"}
# One decode wave at the measured C8-C32 average of 15 rows.
DEFAULT_ROUTE_ROWS = 15


class SelectionError(Exception):
    """Invalid histogram, source metadata or budget."""


def load_counts(path, layers, experts):
    """Row-selection counts as `layers` x `experts` integer matrix."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict):
        for key in ("counts", "natural_expert_counts", "decode_routed_rows"):
            if key in raw:
                raw = raw[key]
                break
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        if len(raw) != layers or any(len(row) != experts for row in raw):
            raise SelectionError(f"{path}: expected {layers}x{experts} nested counts")
        matrix = raw
    elif isinstance(raw, list):
        if len(raw) != layers * experts:
            raise SelectionError(f"{path}: expected {layers * experts} flat counts, got {len(raw)}")
        matrix = [raw[layer * experts:(layer + 1) * experts] for layer in range(layers)]
    else:
        raise SelectionError(f"{path}: unsupported counts encoding")
    for layer, row in enumerate(matrix):
        for expert, count in enumerate(row):
            if not isinstance(count, int) or count < 0:
                raise SelectionError(f"{path}: bad count at layer {layer} expert {expert}: {count!r}")
    return matrix


class ExpertSizes:
    """Per-layer per-expert EXL3 bytes, read from the source's tensor headers."""

    def __init__(self, source, layers, experts, override=None):
        self.source = source
        self.layers, self.experts = layers, experts
        self.rtx = [None] * layers
        self.spark = [None] * layers
        self.bits = [None] * layers
        self.index = self._index()
        if override:
            data = json.loads(Path(override).read_text()) if isinstance(override, (str, Path)) else override
            for layer, value in data.items():
                layer = int(layer)
                if not 0 <= layer < layers:
                    raise SelectionError(f"expert-bytes override has bad layer {layer}")
                if isinstance(value, dict):
                    self.bits[layer] = {k: int(v) for k, v in value["bits"].items()} if "bits" in value else None
                    value = value["bytes"] if "bytes" in value else value["rtx"]
                self.rtx[layer] = int(value)
                self.spark[layer] = int(value) // 2
        self._header_cache = {}

    def _index(self):
        if self.source is None:
            return None
        try:
            size = self.source.size("model.safetensors.index.json")
        except Exception:
            return None
        return json.loads(self.source.read("model.safetensors.index.json", 0, size))["weight_map"]

    def _header(self, shard):
        if shard not in self._header_cache:
            self._header_cache[shard] = tensors_of(read_header(self.source, shard)[1])
        return self._header_cache[shard]

    def _tensor(self, layer, expert, stem, suffix):
        name = f"layers.{layer}.ffn.experts.{expert}.{stem}.{suffix}"
        if self.index is None:
            raise SelectionError("source has no model.safetensors.index.json; pass --expert-bytes")
        shard = self.index.get(name)
        if shard is None:
            raise SelectionError(f"source index lacks {name}")
        meta = self._header(shard).get(name)
        if meta is None:
            raise SelectionError(f"source shard {shard} lacks {name}")
        return shard, meta

    def ensure(self, layer, expert):
        if self.rtx[layer] is not None:
            return
        total = 0
        bits = {}
        for stem in ("w1", "w3", "w2"):
            _, meta = self._tensor(layer, expert, stem, "trellis")
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            shape = meta["shape"]
            if len(shape) != 3 or not isinstance(shape[2], int) or shape[2] <= 0:
                raise SelectionError(f"layers.{layer} expert {expert} {stem}: bad trellis shape {shape}")
            last = shape[2]
            mul1 = False
            if last == 40:
                try:
                    self._tensor(layer, expert, stem, "mul1")
                except SelectionError as error:
                    raise SelectionError(
                        f"layers.{layer} expert {expert} {stem}: K2.5 trellis (last dim 40) requires a .mul1 marker"
                    ) from error
                mul1 = True
            try:
                tier = tier_from_trellis_last_dim(last, mul1=mul1)
            except ValueError as error:
                raise SelectionError(f"layers.{layer} expert {expert} {stem}: {error}") from error
            bits[KINDS[stem]] = tier
            total += size
        self.rtx[layer] = total
        # TP2 halves the intermediate axis; both halves keep the tier bits.
        self.spark[layer] = total // 2
        self.bits[layer] = bits

    def resident(self, layers):
        for layer in layers:
            if self.rtx[layer] is None:
                # One expert of the layer is enough to price it (same tier).
                self.ensure(layer, 0)
        return [self.rtx[layer] for layer in layers]


def appearance(count, total, routes):
    if total <= 0 or count <= 0:
        return 0.0
    p = count / total
    return 1.0 - (1.0 - p) ** routes


def select(counts, sizes, k=None, budget=None, rows=DEFAULT_ROUTE_ROWS):
    """Choose (layer -> [expert]) plus the saved-bytes estimate.

    `k` keeps the top k per layer; `budget` greedily adds the globally best
    marginal expert (fraction of a wave that hits it, times the Spark half
    it would have read) until the resident-byte cap is reached.
    """
    layers, experts = len(counts), len(counts[0])
    sizes.resident(range(layers))
    routes = rows * 6
    totals = [sum(row) for row in counts]
    chosen = [set() for _ in range(layers)]
    if k is not None:
        if not 1 <= k <= experts:
            raise SelectionError(f"--k must be 1..{experts}")
        for layer in range(layers):
            ranked = sorted(range(experts), key=lambda e: (-counts[layer][e], e))
            chosen[layer] = set(ranked[:k])
        used = sum(len(c) for c in chosen)
        if budget is not None and sum(sizes.rtx[layer] * len(chosen[layer]) for layer in range(layers)) > budget:
            raise SelectionError("--k selection exceeds --gib budget; drop --k and use --gib alone")
    else:
        if budget is None or budget <= 0:
            raise SelectionError("select needs --k or a positive --gib budget")
        used = 0
        value = {}  # (layer, expert) -> current marginal saved Spark bytes per wave
        for layer in range(layers):
            total = totals[layer]
            for expert in range(experts):
                if counts[layer][expert] > 0:
                    value[(layer, expert)] = appearance(counts[layer][expert], total, routes) * sizes.spark[layer]
        # Global greedy by saved bytes per resident byte (exact marginal per expert).
        candidates = sorted(value, key=lambda key: (-value[key] / sizes.rtx[key[0]], key))
        for layer, expert in candidates:
            cost = sizes.rtx[layer]
            if sum(sizes.rtx[l] * len(chosen[l]) for l in range(layers)) + cost > budget:
                continue
            chosen[layer].add(expert)
            used += 1
        if used == 0:
            raise SelectionError("budget admits no expert")
    saved = 0.0
    for layer in range(layers):
        total = totals[layer]
        for expert in chosen[layer]:
            saved += appearance(counts[layer][expert], total, routes) * sizes.spark[layer]
    resident = sum(sizes.rtx[layer] * len(chosen[layer]) for layer in range(layers))
    if budget is not None and resident > budget:
        raise SelectionError(f"selection needs {resident} bytes, budget is {budget}")
    return chosen, {"routes_per_wave": routes, "rows_per_wave": rows,
                    "resident_bytes": resident, "experts": used,
                    "selected_spark_half_bytes": sum(sizes.spark[layer] * len(chosen[layer]) for layer in range(layers)),
                    "expected_spark_bytes_saved_per_wave": saved}


def checkpoint_decoder_tiers(sizes):
    """Checkpoint-wide package tiers: [25, 3] when routed K2.5 is present."""
    observed = set()
    for entry in sizes.bits:
        if isinstance(entry, dict):
            observed.update(entry.values())
    if K25 in observed:
        if not observed <= {K25, 3}:
            raise SelectionError(f"unsupported mixed K2.5 EXL3 routed tiers {sorted(observed)}; expected K2.5 with K3")
        return [K25, 3]
    return [2, 3]


def pack_document(counts, sizes, chosen, stats, model=None, revision=None, mode="k", k=None, budget=None):
    layers = []
    for layer, experts in enumerate(chosen):
        if not experts:
            continue
        sizes.ensure(layer, min(experts))
        experts = sorted(experts)
        layers.append({"layer": layer, "experts": experts, "bits": sizes.bits[layer],
                       "expert_rtx_bytes": sizes.rtx[layer], "expert_spark_bytes": sizes.spark[layer],
                       "file": f"hot-{layer:03d}.safetensors"})
    return {"schema": SCHEMA, "model": model, "revision": revision,
            "hidden": 5120, "intermediate": 2304, "experts": len(counts[0]),
            "topk": 6, "layers": len(counts), "decoder_tiers": checkpoint_decoder_tiers(sizes),
            "selection": {"mode": mode, "k": k, "budget_bytes": budget, **stats},
            "totals": {"rtx_bytes": stats["resident_bytes"],
                       "estimated_spark_bytes_saved_per_wave": stats["expected_spark_bytes_saved_per_wave"]},
            "layers_selected": layers}


def write_pack(pack, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hot-experts.json").write_text(json.dumps(pack, indent=1, sort_keys=True) + "\n")
    return out


def fetch(pack, out, source, marker_source=None):
    """Copy the chosen tensors' exact bytes into per-layer safetensors files.

    Byte ranges are batched per (reader, shard): one ssh leg (or one open file)
    per shard, not one per tensor.
    """
    out = Path(out)
    marker = marker_source or source
    index = json.loads(source.read("model.safetensors.index.json", 0,
                                   source.size("model.safetensors.index.json")))["weight_map"]
    headers = {}

    def header(reader, shard):
        key = (id(reader), shard)
        if key not in headers:
            base, hdr, _ = read_header(reader, shard)
            headers[key] = (base, tensors_of(hdr))
        return headers[key]

    marker_shards = None

    def marker_shard(shard):
        """The marker snapshot may rename the source pack's shards (model->mia).

        Match the shard suffix against the marker's own index so any published
        prefix (model-, mia-, s-) resolves without a hard-coded mapping.
        """
        nonlocal marker_shards
        candidates = [shard.replace("model-", "mia-", 1), shard.replace("mia-", "model-", 1), shard]
        if marker_shards is None:
            try:
                marker_shards = set(json.loads(marker.read("model.safetensors.index.json", 0,
                    marker.size("model.safetensors.index.json")))["weight_map"].values())
            except Exception:
                marker_shards = set()
        suffix = shard.split("-", 1)[-1]
        candidates += [name for name in marker_shards if name.split("-", 1)[-1] == suffix]
        for name in candidates:
            try:
                marker.size(name)
                return name
            except Exception:
                continue
        raise SelectionError(f"marker snapshot lacks shard {shard}")

    written = {}
    for entry in pack["layers_selected"]:
        layer = entry["layer"]
        entries, tokens = [], {}
        for expert in entry["experts"]:
            for stem in ("w1", "w3", "w2"):
                for suffix in SUFFIXES:
                    name = f"layers.{layer}.ffn.experts.{expert}.{stem}.{suffix}"
                    shard = index.get(name)
                    if shard is None:
                        raise SelectionError(f"source index lacks {name}")
                    if suffix == "trellis":
                        reader, read_shard = source, shard
                    else:
                        reader, read_shard = marker, marker_shard(shard)
                    base, meta = header(reader, read_shard)
                    if name not in meta:
                        raise SelectionError(f"{read_shard} lacks {name}")
                    m = meta[name]
                    nbytes = m["data_offsets"][1] - m["data_offsets"][0]
                    tokens[name] = (reader, read_shard, base + m["data_offsets"][0], nbytes, name)
                    entries.append((name, m["dtype"], m["shape"], nbytes, tokens[name]))
        groups = {}
        for reader, shard, offset, nbytes, name in tokens.values():
            groups.setdefault((id(reader), shard), (reader, shard, []))[2].append((offset, nbytes, name))
        cache = {}
        for reader, shard, ranges in groups.values():
            data = read_many(reader, shard, [(offset, nbytes) for offset, nbytes, _ in ranges])
            position = 0
            for _, nbytes, name in ranges:
                cache[name] = data[position:position + nbytes]
                position += nbytes

        def grab(token, nbytes):
            data = cache[token[4]]
            if len(data) != nbytes:
                raise SelectionError(f"short read for {token[4]}")
            return data
        write_safetensors(out / entry["file"], entries, grab)
        values = set()
        for expert in entry["experts"]:
            for stem in ("w1", "w3", "w2"):
                name = f"layers.{layer}.ffn.experts.{expert}.{stem}.mul1"
                values.add(struct.unpack("<i", cache[name])[0])
        if len(values) != 1:
            raise SelectionError(f"layer {layer}: mixed mul1 markers {sorted(values)}")
        entry["codebook_marker_value"] = values.pop()
        written[entry["file"]] = (out / entry["file"]).stat().st_size
    pack["files"] = dict(sorted(written.items()))
    write_pack(pack, out)
    return pack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", required=True, help="routing histogram JSON (live routing extract)")
    parser.add_argument("--out", required=True, help="hot pack directory")
    parser.add_argument("--source", help="real EXL3 publication: local dir or ssh://host/path (for .trellis bytes and sizes)")
    parser.add_argument("--marker-source", help="snapshot carrying real .suh/.svh/.mul1 bytes (default: --source)")
    parser.add_argument("--expert-bytes", help="JSON {layer: rtx_bytes} instead of reading source headers")
    parser.add_argument("--k", type=int, help="top-k experts per routed layer")
    parser.add_argument("--gib", type=float, help="resident byte budget in GiB (ignored with --k unless it overflows)")
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--rows-per-wave", type=int, default=DEFAULT_ROUTE_ROWS)
    parser.add_argument("--select-only", action="store_true", help="write hot-experts.json without fetching bytes")
    parser.add_argument("--no-fetch", action="store_true", help="alias of --select-only")
    args = parser.parse_args(argv)

    counts = load_counts(args.counts, args.layers, args.experts)
    source = make_reader(args.source, None, None) if args.source else None
    marker_source = make_reader(args.marker_source, None, None) if args.marker_source else source
    sizes = ExpertSizes(source, args.layers, args.experts, args.expert_bytes)
    budget = int(args.gib * (1 << 30)) if args.gib else None
    if args.k is None and budget is None:
        parser.error("choose --k or --gib")
    chosen, stats = select(counts, sizes, k=args.k, budget=budget, rows=args.rows_per_wave)
    pack = pack_document(counts, sizes, chosen, stats, mode="k" if args.k is not None else "gib",
                         k=args.k, budget=budget)
    write_pack(pack, args.out)
    if (args.select_only or args.no_fetch) or source is None:
        print(json.dumps({"out": str(args.out), "layers": len(pack["layers_selected"]),
                          "experts": stats["experts"], "resident_bytes": stats["resident_bytes"],
                          "expected_spark_bytes_saved_per_wave": stats["expected_spark_bytes_saved_per_wave"]}))
        return 0
    fetch(pack, args.out, source, marker_source)
    print(json.dumps({"out": str(args.out), "layers": len(pack["layers_selected"]),
                      "experts": stats["experts"], "resident_bytes": stats["resident_bytes"],
                      "expected_spark_bytes_saved_per_wave": stats["expected_spark_bytes_saved_per_wave"]}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SelectionError as error:
        print(f"v41_hot_experts: {error}", file=sys.stderr)
        sys.exit(2)
