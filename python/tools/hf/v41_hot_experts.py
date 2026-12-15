#!/usr/bin/env python3
"""Select a V4.1 hot-expert set and extract its real EXL3 bytes into a hot pack.

A hot pack is a small, self-contained directory the coordinator (and, for the
expert-map only, the Spark workers) reads at launch:

    <out>/hot-experts.json
    <out>/hot-LLL.safetensors      one file per selected backbone layer

Selection (either `--k` or `--gib`):
  * `--k N` keeps the N most-selected experts of every routed layer.
  * `--gib G` fills a whole-pack byte budget greedily by expected Spark bytes
    saved per resident byte, so it mixes layers (K2.5 layers 18-25 are cheaper)
    and never wastes budget on a layer whose next expert is colder.
Frequencies come from `--route-log` (the `PROFILE=expert-routes` JSONL: every
serving decode/verify Spark wave's post-top-p expert ids; masked ids UINT32_MAX
or -1 and zero-weight slots are ignored and prefill waves are skipped), or
from `--counts` (an `expert_usage` routing histogram, which is recorded before
`EXPERT_TOPP` and is therefore raw routing rather than post-top-p). Each
expert is scored by the UNION probability that at least one of R decode/verify
rows selects it: for route logs this is the empirical per-layer fraction of
waves containing the expert, otherwise `1 - (1 - p_row)^R` with the per-row
selection share `p_row = count / rows` (a node/row selects an expert at most
once, not `topk` independent slot draws). The pack records the source and
whether masked routes were filtered (`selection.route_source`,
`selection.top_p_filtered`). `--rows-per-wave` accepts one R or a range such
as `5-15`.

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
import math
import os
import struct
import sys
from collections import Counter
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
ROUTE_DOC_SCHEMA = "cuteafd.v41-hot-routing.v1"
SUFFIXES = ("trellis", "suh", "svh", "mul1")
KINDS = {"w1": "gate", "w3": "up", "w2": "down"}
TOPK = 6
# Decode/verify waves only; prefill is deliberately unaffected by HOT_EXPERTS.
ROUTE_LOG_KINDS = ("decode", "mtp_verify")
# One decode wave at the measured C8-C32 average of 15 rows.
DEFAULT_ROUTE_ROWS = 15


class SelectionError(Exception):
    """Invalid histogram, source metadata or budget."""


def parse_rows(value):
    """One positive R or a range/list such as `5-15` or `5,10,15` (inclusive)."""
    if isinstance(value, int) and not isinstance(value, bool):
        targets = [value]
    elif isinstance(value, (list, tuple)):
        targets = list(value)
    else:
        text = str(value).strip()
        if "-" in text and "," not in text:
            low, _, high = text.partition("-")
            low, high = int(low), int(high)
            if low > high:
                raise SelectionError(f"--rows-per-wave range is reversed: {value!r}")
            targets = list(range(low, high + 1))
        else:
            targets = [int(part) for part in text.split(",") if part.strip()]
    if not targets or any(not isinstance(r, int) or isinstance(r, bool) or r <= 0 for r in targets):
        raise SelectionError(f"--rows-per-wave must be positive row counts, got {value!r}")
    return targets[0] if len(targets) == 1 else targets


def _counts_matrix(raw, layers, experts, path):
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
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise SelectionError(f"{path}: bad count at layer {layer} expert {expert}: {count!r}")
    return matrix


def load_counts(path, layers, experts):
    """Row-selection counts as `layers` x `experts` integer matrix."""
    raw = json.loads(Path(path).read_text())
    return _counts_matrix(raw, layers, experts, path)


def _expert_usage_counts(raw):
    if isinstance(raw, dict):
        if isinstance(raw.get("expert_usage"), dict):
            raw = raw["expert_usage"]
        if isinstance(raw.get("windows"), dict):
            total = raw["windows"].get("total", {})
            if "decode_routed_rows" in total:
                return total["decode_routed_rows"]
    return raw


def _validate_routing_layers(doc, layers, experts, path):
    if "rows_by_layer" in doc:
        rows = doc["rows_by_layer"]
        if not isinstance(rows, list) or len(rows) != layers or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in rows):
            raise SelectionError(f"{path}: rows_by_layer must be {layers} non-negative ints")
    if "waves_by_layer" in doc:
        waves = doc["waves_by_layer"]
        if not isinstance(waves, list) or len(waves) != layers or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in waves):
            raise SelectionError(f"{path}: waves_by_layer must be {layers} non-negative ints")
    if "wave_hits" in doc:
        hits = doc["wave_hits"]
        if not (isinstance(hits, list) and len(hits) == layers
                and all(isinstance(row, list) and len(row) == experts
                        and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= doc["waves_by_layer"][l]
                                for v in row)
                        for l, row in enumerate(hits))):
            raise SelectionError(f"{path}: wave_hits must be {layers}x{experts} counts within waves_by_layer")


def load_routing(path, layers, experts):
    """Normalized routing document from counts or `/v1/stats` expert_usage.

    `expert_usage` counts are recorded before `EXPERT_TOPP`, so this source is
    raw routing (`top_p_filtered=False`); use `--route-log` when available.
    """
    original = json.loads(Path(path).read_text())
    matrix = _counts_matrix(_expert_usage_counts(original), layers, experts, path)
    doc = {"schema": ROUTE_DOC_SCHEMA, "route_source": "counts",
           "top_p_filtered": False, "counts": matrix}
    if isinstance(original, dict):
        for key in ("rows_by_layer", "waves_by_layer", "wave_hits", "masked_routes",
                    "valid_routes", "rows", "waves", "source_files", "kinds", "records",
                    "skipped_kinds", "malformed_lines"):
            if key in original:
                doc[key] = original[key]
        if "route_source" in original:
            doc["route_source"] = original["route_source"]
        if "top_p_filtered" in original:
            doc["top_p_filtered"] = bool(original["top_p_filtered"])
        if isinstance(original.get("expert_usage"), dict) or isinstance(original.get("windows"), dict):
            doc["route_source"] = "expert_usage_decode"
            doc["top_p_filtered"] = False
    _validate_routing_layers(doc, layers, experts, path)
    if "wave_hits" in doc and "waves_by_layer" not in doc:
        raise SelectionError(f"{path}: wave_hits needs waves_by_layer")
    return doc


def load_route_log(paths, layers, experts, kinds=ROUTE_LOG_KINDS):
    """Post-top-p decode/verify histogram and per-wave union from route JSONL.

    Reads the coordinator's `PROFILE=expert-routes` log. Masked routes
    (`id = UINT32_MAX` / `-1`, or gate weight <= 0 when weights are logged) and
    prefill waves are skipped. `counts[l][e]` is the number of rows selecting
    the expert; `wave_hits[l][e]` is the number of decode/verify waves that
    selected it at least once (the empirical union appearance).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    counts = [[0] * experts for _ in range(layers)]
    wave_hits = [[0] * experts for _ in range(layers)]
    rows_by_layer = [0] * layers
    waves_by_layer = [0] * layers
    skipped_kinds = Counter()
    malformed = 0
    masked = 0
    valid = 0
    records = 0
    source_files = []
    for path in paths:
        path = Path(path)
        source_files.append(str(path))
        with path.open(errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if record.get("event") != "expert_routes":
                    continue
                kind = str(record.get("kind", ""))
                if kind not in kinds:
                    skipped_kinds[kind] += 1
                    continue
                layer = record.get("layer")
                if not isinstance(layer, int) or isinstance(layer, bool) or not 0 <= layer < layers:
                    raise SelectionError(f"{path}: route record has bad layer {layer!r}")
                rows = record.get("rows")
                if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
                    raise SelectionError(f"{path}: route record has bad rows {rows!r}")
                records += 1
                rows_by_layer[layer] += rows
                waves_by_layer[layer] += 1
                if "topk" in record:
                    topk_rows = record["topk"]
                    weights = record.get("weights")
                    if not isinstance(topk_rows, list):
                        raise SelectionError(f"{path}: route record topk is not a list")
                    wave_seen = set()
                    for row_index, row in enumerate(topk_rows):
                        if not isinstance(row, list):
                            raise SelectionError(f"{path}: route record topk row is not a list")
                        weight_row = None
                        if isinstance(weights, list) and row_index < len(weights) and isinstance(weights[row_index], list):
                            weight_row = weights[row_index]
                        row_seen = set()
                        for slot, raw_id in enumerate(row):
                            try:
                                expert = int(raw_id)
                            except (TypeError, ValueError):
                                masked += 1
                                continue
                            if expert < 0 or expert >= experts:
                                masked += 1
                                continue
                            if weight_row is not None and slot < len(weight_row):
                                weight = weight_row[slot]
                                if not isinstance(weight, (int, float)) or isinstance(weight, bool) \
                                        or not math.isfinite(weight) or weight <= 0.0:
                                    masked += 1
                                    continue
                            valid += 1
                            if expert not in row_seen:
                                counts[layer][expert] += 1
                                row_seen.add(expert)
                                wave_seen.add(expert)
                    for expert in wave_seen:
                        wave_hits[layer][expert] += 1
                elif "expert_rows" in record:
                    for pair in record["expert_rows"]:
                        if not isinstance(pair, list) or len(pair) != 2:
                            raise SelectionError(f"{path}: route record expert_rows pair is malformed")
                        expert, count = int(pair[0]), int(pair[1])
                        if expert < 0 or expert >= experts:
                            masked += max(0, count)
                            continue
                        if count <= 0:
                            continue
                        counts[layer][expert] += count
                        wave_hits[layer][expert] += 1
                        valid += count
                else:
                    malformed += 1
    waves = sum(waves_by_layer)
    if waves == 0:
        raise SelectionError(
            f"route log {', '.join(source_files)} has no {'/'.join(kinds)} waves "
            f"(skipped kinds: {dict(skipped_kinds)}; malformed lines: {malformed})")
    missing = [layer for layer, count in enumerate(waves_by_layer) if count == 0]
    if missing:
        raise SelectionError(f"route log lacks decode/verify waves for layers {missing}")
    return {
        "schema": ROUTE_DOC_SCHEMA,
        "route_source": "route_log",
        "top_p_filtered": True,
        "source_files": source_files,
        "kinds": list(kinds),
        "records": records,
        "skipped_kinds": dict(skipped_kinds),
        "malformed_lines": malformed,
        "masked_routes": masked,
        "valid_routes": valid,
        "rows": sum(rows_by_layer),
        "waves": waves,
        "rows_by_layer": rows_by_layer,
        "waves_by_layer": waves_by_layer,
        "wave_hits": wave_hits,
        "counts": counts,
    }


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


def appearance(count, total, routes, topk=TOPK, row_total=None):
    """Probability that at least one of `routes` rows selects the expert.

    A row selects an expert at most once, so the per-row probability is
    `count / rows` when the row count is known, or `topk * count / total` for
    a raw routing histogram whose slot total is `topk * rows`. The old
    `(1 - count/total)^(topk*rows)` model treated the slots as independent
    draws and mispriced the union saturation at verify-row counts.
    """
    if count <= 0:
        return 0.0
    if row_total is not None and row_total > 0:
        p = count / row_total
    elif total > 0:
        p = topk * count / total
    else:
        return 0.0
    p = min(1.0, max(0.0, p))
    targets = list(routes) if isinstance(routes, (list, tuple)) else [routes]
    if not targets or any(r <= 0 for r in targets):
        return 0.0
    return sum(1.0 - (1.0 - p) ** r for r in targets) / len(targets)


def hit_probabilities(routing, rows=DEFAULT_ROUTE_ROWS, topk=TOPK):
    """Per-(layer, expert) union hit probability and its model description."""
    counts = routing["counts"]
    layers, experts = len(counts), len(counts[0])
    targets = list(rows) if isinstance(rows, (list, tuple)) else [rows]
    if not targets or any(not isinstance(r, int) or isinstance(r, bool) or r <= 0 for r in targets):
        raise SelectionError(f"--rows-per-wave must be positive row counts, got {rows!r}")
    wave_hits = routing.get("wave_hits")
    waves_by_layer = routing.get("waves_by_layer")
    rows_by_layer = routing.get("rows_by_layer")
    probabilities = [[0.0] * experts for _ in range(layers)]
    if wave_hits is not None and waves_by_layer is not None and any(w > 0 for w in waves_by_layer):
        model = "empirical_wave_union"
        for layer in range(layers):
            waves = waves_by_layer[layer]
            if waves <= 0:
                continue
            probabilities[layer] = [min(1.0, hit / waves) for hit in wave_hits[layer]]
    else:
        model = "per_row_union"
        for layer in range(layers):
            row = counts[layer]
            total = sum(row)
            if rows_by_layer is not None and rows_by_layer[layer] > 0:
                row_total = rows_by_layer[layer]
            else:
                row_total = total / topk if total > 0 else 0.0
            if row_total <= 0:
                continue
            for expert, count in enumerate(row):
                if count > 0:
                    probabilities[layer][expert] = appearance(
                        count, total, targets, topk=topk, row_total=row_total)
    meta = {"hit_probability_model": model,
            "rows_per_wave": rows,
            "rows_targets": targets,
            "topk": topk}
    return probabilities, meta


def select(counts, sizes, k=None, budget=None, rows=DEFAULT_ROUTE_ROWS,
           routing=None, rows_by_layer=None, wave_hits=None, waves_by_layer=None,
           topk=TOPK):
    """Choose (layer -> [expert]) plus the expected saved-bytes estimate.

    `k` keeps the top k per layer; `budget` greedily adds the globally best
    expert by expected distinct-expert Spark bytes saved per resident byte
    (union hit probability at R decode/verify rows times the Spark half it
    would have read) until the resident-byte cap is reached. With a route log
    (`routing`), the probability is the empirical post-top-p per-wave fraction.
    """
    if routing is None:
        routing = {"counts": counts, "rows_by_layer": rows_by_layer,
                   "wave_hits": wave_hits, "waves_by_layer": waves_by_layer}
    probabilities, meta = hit_probabilities(routing, rows=rows, topk=topk)
    layers, experts = len(counts), len(counts[0])
    sizes.resident(range(layers))
    chosen = [set() for _ in range(layers)]
    resident = 0
    if k is not None:
        if not 1 <= k <= experts:
            raise SelectionError(f"--k must be 1..{experts}")
        for layer in range(layers):
            ranked = sorted(range(experts),
                            key=lambda e: (-probabilities[layer][e], -counts[layer][e], e))
            chosen[layer] = set(ranked[:k])
        used = sum(len(c) for c in chosen)
        resident = sum(sizes.rtx[layer] * len(chosen[layer]) for layer in range(layers))
        if budget is not None and resident > budget:
            raise SelectionError("--k selection exceeds --gib budget; drop --k and use --gib alone")
    else:
        if budget is None or budget <= 0:
            raise SelectionError("select needs --k or a positive --gib budget")
        used = 0
        value = {}  # (layer, expert) -> expected saved Spark bytes per wave
        for layer in range(layers):
            for expert in range(experts):
                if counts[layer][expert] > 0 and probabilities[layer][expert] > 0:
                    value[(layer, expert)] = probabilities[layer][expert] * sizes.spark[layer]
        # Global greedy by saved bytes per resident byte (exact linear value per expert).
        candidates = sorted(value, key=lambda key: (-value[key] / sizes.rtx[key[0]], key))
        for layer, expert in candidates:
            cost = sizes.rtx[layer]
            if resident + cost > budget:
                continue
            chosen[layer].add(expert)
            resident += cost
            used += 1
        if used == 0:
            raise SelectionError("budget admits no expert")
    baseline = sum(probabilities[layer][expert] * sizes.spark[layer]
                   for layer in range(layers) for expert in range(experts))
    saved = sum(probabilities[layer][expert] * sizes.spark[layer]
                for layer in range(layers) for expert in chosen[layer])
    resident = sum(sizes.rtx[layer] * len(chosen[layer]) for layer in range(layers))
    if budget is not None and resident > budget:
        raise SelectionError(f"selection needs {resident} bytes, budget is {budget}")
    stats = {
        "routes_per_wave": (rows * topk if isinstance(rows, int) else [r * topk for r in rows]),
        "rows_per_wave": rows,
        "hit_probability_model": meta["hit_probability_model"],
        "topk": topk,
        "resident_bytes": resident,
        "experts": used,
        "selected_spark_half_bytes": sum(sizes.spark[layer] * len(chosen[layer]) for layer in range(layers)),
        "baseline_spark_bytes_per_wave": baseline,
        "expected_spark_bytes_saved_per_wave": saved,
        "expected_spark_bytes_saved_fraction": (saved / baseline) if baseline > 0 else 0.0,
    }
    for key in ("route_source", "top_p_filtered", "masked_routes", "valid_routes",
                "rows", "waves", "records", "skipped_kinds", "malformed_lines", "source_files"):
        if key in routing:
            stats[key] = routing[key]
    return chosen, stats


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
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--counts", help="routing histogram JSON (expert_usage or nested/flat counts)")
    source_group.add_argument("--route-log", action="append", metavar="JSONL",
                              help="PROFILE=expert-routes log (repeatable); post-top-p decode/verify routing")
    parser.add_argument("--write-counts", metavar="JSON",
                        help="write the normalized routing document (counts, rows, wave_hits) to JSON")
    parser.add_argument("--routing-only", action="store_true",
                        help="write --write-counts and exit without selecting or fetching a pack")
    parser.add_argument("--out", help="hot pack directory")
    parser.add_argument("--source", help="real EXL3 publication: local dir or ssh://host/path (for .trellis bytes and sizes)")
    parser.add_argument("--marker-source", help="snapshot carrying real .suh/.svh/.mul1 bytes (default: --source)")
    parser.add_argument("--expert-bytes", help="JSON {layer: rtx_bytes} instead of reading source headers")
    parser.add_argument("--k", type=int, help="top-k experts per routed layer")
    parser.add_argument("--gib", type=float, help="resident byte budget in GiB (ignored with --k unless it overflows)")
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--rows-per-wave", type=parse_rows, default=DEFAULT_ROUTE_ROWS,
                        help="verify rows R for union hit probability: one int or a range such as 5-15")
    parser.add_argument("--select-only", action="store_true", help="write hot-experts.json without fetching bytes")
    parser.add_argument("--no-fetch", action="store_true", help="alias of --select-only")
    args = parser.parse_args(argv)

    if args.routing_only and not args.write_counts:
        parser.error("--routing-only needs --write-counts")
    if not args.routing_only and not args.out:
        parser.error("--out is required unless --routing-only")

    if args.route_log:
        routing = load_route_log(args.route_log, args.layers, args.experts)
    else:
        routing = load_routing(args.counts, args.layers, args.experts)
    if args.write_counts:
        target = Path(args.write_counts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(routing, indent=1, sort_keys=True) + "\n")
    if args.routing_only:
        print(json.dumps({"routing": args.write_counts, "route_source": routing.get("route_source"),
                          "top_p_filtered": routing.get("top_p_filtered", False),
                          "rows": routing.get("rows"), "waves": routing.get("waves"),
                          "masked_routes": routing.get("masked_routes", 0)}))
        return 0
    counts = routing["counts"]
    source = make_reader(args.source, None, None) if args.source else None
    marker_source = make_reader(args.marker_source, None, None) if args.marker_source else source
    sizes = ExpertSizes(source, args.layers, args.experts, args.expert_bytes)
    budget = int(args.gib * (1 << 30)) if args.gib else None
    if args.k is None and budget is None:
        parser.error("choose --k or --gib")
    chosen, stats = select(counts, sizes, k=args.k, budget=budget, rows=args.rows_per_wave,
                           routing=routing)
    pack = pack_document(counts, sizes, chosen, stats, mode="k" if args.k is not None else "gib",
                         k=args.k, budget=budget)
    write_pack(pack, args.out)
    summary = {"out": str(args.out), "layers": len(pack["layers_selected"]),
               "experts": stats["experts"], "resident_bytes": stats["resident_bytes"],
               "hit_probability_model": stats["hit_probability_model"],
               "route_source": stats.get("route_source"),
               "top_p_filtered": stats.get("top_p_filtered", False),
               "expected_spark_bytes_saved_per_wave": stats["expected_spark_bytes_saved_per_wave"],
               "expected_spark_bytes_saved_fraction": stats["expected_spark_bytes_saved_fraction"]}
    if (args.select_only or args.no_fetch) or source is None:
        print(json.dumps(summary))
        return 0
    fetch(pack, args.out, source, marker_source)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SelectionError as error:
        print(f"v41_hot_experts: {error}", file=sys.stderr)
        sys.exit(2)
