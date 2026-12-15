from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS / "hf") not in sys.path:
    sys.path.insert(0, str(TOOLS / "hf"))

import v41_hot_experts as hot  # noqa: E402
from compose_v41_exl3_hybrid import write_safetensors  # noqa: E402


def trellis_words(bits):
    return 40 if bits == 25 else 16 * bits


def entries(bits, marker=0x31, codebook="mul1"):
    """One layer of four experts x three projections of test tensors."""
    width = trellis_words(bits)
    out = []
    for expert in range(4):
        for stem in ("w1", "w3", "w2"):
            name = f"layers.L.ffn.experts.{expert}.{stem}"
            out.append((name + ".trellis", "I16", [4, 4, width], 4 * 4 * width * 2,
                        ("trellis", expert, stem)))
            out.append((name + ".suh", "F16", [8], 16, ("suh", expert, stem)))
            out.append((name + ".svh", "F16", [8], 16, ("svh", expert, stem)))
            out.append((name + "." + codebook, "I32", [], 4, ("mul1", expert, stem, marker)))
    return out


def fixture(root: Path, bits=(3, 2), marker=0x31, codebook="mul1"):
    root.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for layer, layer_bits in enumerate(bits):
        name = f"s-{layer:05d}.safetensors"
        rows = []
        for entry in entries(layer_bits, marker, codebook):
            rows.append((entry[0].replace("layers.L", f"layers.{layer}"), entry[1], entry[2], entry[3], entry[4]))
        def fetch(token, nbytes):
            kind, expert, stem = token[0], token[1], token[2]
            if kind == "mul1":
                return struct.pack("<i", token[3])
            return bytes([(hash((kind, expert, stem)) + i) % 251 for i in range(nbytes)])
        write_safetensors(root / name, rows, fetch)
        for row in rows:
            weight_map[row[0]] = name
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return root


def counts_file(tmp_path: Path, matrix):
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(matrix))
    return path


def run(tmp_path, monkeypatch, *args):
    argv = [*map(str, args)]
    if "--layers" not in argv:
        argv += ["--layers", "2", "--experts", "4"]
    monkeypatch.setattr(sys, "argv", ["v41_hot_experts.py", *argv])
    return hot.main(argv)


def test_k_selection_keeps_the_hottest_experts_per_layer(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src")
    counts = counts_file(tmp_path, [[1, 9, 9, 0], [5, 0, 0, 1]])
    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--counts", counts, "--source", source, "--k", 2,
        "--out", out, "--select-only")
    pack = json.loads((out / "hot-experts.json").read_text())
    assert [(l["layer"], l["experts"]) for l in pack["layers_selected"]] == [(0, [1, 2]), (1, [0, 3])]
    # Full-width K3/K2 trellis prices; TP2 halves the Spark bytes.
    assert pack["layers_selected"][0]["expert_rtx_bytes"] == 3 * 4 * 4 * 48 * 2
    assert pack["layers_selected"][0]["expert_spark_bytes"] == pack["layers_selected"][0]["expert_rtx_bytes"] // 2
    assert pack["layers_selected"][1]["expert_rtx_bytes"] == 3 * 4 * 4 * 32 * 2
    assert pack["totals"]["rtx_bytes"] == 4 * pack["layers_selected"][0]["expert_rtx_bytes"] // 2 + 2 * pack["layers_selected"][1]["expert_rtx_bytes"]


def test_k25_tier_prices_40_uint16_tiles_and_declares_25_3_package(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src", bits=(25, 3))
    counts = counts_file(tmp_path, [[9, 1, 0, 0], [9, 1, 0, 0]])
    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--counts", counts, "--source", source, "--k", 1,
        "--out", out, "--select-only")
    pack = json.loads((out / "hot-experts.json").read_text())
    assert pack["decoder_tiers"] == [25, 3]
    first, second = pack["layers_selected"]
    assert first["layer"] == 0 and first["bits"] == {"gate": 25, "up": 25, "down": 25}
    assert first["expert_rtx_bytes"] == 3 * 4 * 4 * 40 * 2
    assert second["layer"] == 1 and second["bits"] == {"gate": 3, "up": 3, "down": 3}
    assert second["expert_rtx_bytes"] == 3 * 4 * 4 * 48 * 2


def test_k25_trellis_without_mul1_marker_is_rejected(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src", bits=(25,), codebook="mcg")
    counts = counts_file(tmp_path, [[1, 0, 0, 0]])
    with pytest.raises(hot.SelectionError, match="requires a .mul1 marker"):
        run(tmp_path, monkeypatch, "--counts", counts, "--source", source, "--k", 1,
            "--layers", "1", "--experts", "4", "--out", tmp_path / "pack", "--select-only")


def test_budget_greedy_prefers_the_cheaper_k2_layer(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src")
    counts = counts_file(tmp_path, [[10, 0, 0, 0], [10, 0, 0, 0]])
    out = tmp_path / "pack"
    # Room for exactly one K2 expert and none of K3; equal routing weight.
    k3, k2 = 3 * 4 * 4 * 48 * 2, 3 * 4 * 4 * 32 * 2
    run(tmp_path, monkeypatch, "--counts", counts, "--source", source,
        "--gib", k2 / (1 << 30), "--out", out, "--select-only")
    pack = json.loads((out / "hot-experts.json").read_text())
    assert [(l["layer"], l["experts"]) for l in pack["layers_selected"]] == [(1, [0])]
    assert pack["totals"]["rtx_bytes"] == k2 > 0
    assert k3 > k2


def test_selection_rejects_bad_histograms_and_zero_budget(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src")
    with pytest.raises(hot.SelectionError):
        hot.load_counts(counts_file(tmp_path, [1, 2, 3]), 2, 4)
    with pytest.raises(hot.SelectionError):
        hot.load_counts(counts_file(tmp_path, [[1, -1, 0, 0], [0, 0, 0, 0]]), 2, 4)
    counts = counts_file(tmp_path, [[1, 0, 0, 0], [1, 0, 0, 0]])
    with pytest.raises(hot.SelectionError, match="budget admits no expert"):
        run(tmp_path, monkeypatch, "--counts", counts, "--source", source,
            "--gib", 1e-9, "--out", tmp_path / "pack", "--select-only")


def test_fetch_writes_only_the_chosen_ranges_trellis_from_source_markers_from_marker(
        tmp_path, monkeypatch):
    bits = (3, 2)
    source = fixture(tmp_path / "src", bits=bits, marker=0x31)
    marker = fixture(tmp_path / "marker", bits=bits, marker=0x777)
    counts = counts_file(tmp_path, [[5, 1, 0, 0], [5, 1, 0, 0]])
    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--counts", counts, "--source", source, "--marker-source", marker,
        "--k", 1, "--out", out)
    pack = json.loads((out / "hot-experts.json").read_text())
    assert pack["files"]
    for layer in pack["layers_selected"]:
        assert layer["codebook_marker_value"] == 0x777
        data = (out / layer["file"]).read_bytes()
        (hlen,) = struct.unpack("<Q", data[:8])
        header = json.loads(data[8:8 + hlen])
        names = set(header) - {"__metadata__"}
        assert names == {f"layers.{layer['layer']}.ffn.experts.0.{stem}.{suffix}"
                         for stem in ("w1", "w3", "w2") for suffix in hot.SUFFIXES}
        base = 8 + hlen
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            payload = data[base + meta["data_offsets"][0]:base + meta["data_offsets"][1]]
            if name.endswith(".trellis"):
                nbytes = len(payload)
                assert payload == bytes([(hash(("trellis", 0, name.split(".")[5])) + i) % 251
                                         for i in range(nbytes)])
            elif name.endswith(".mul1"):
                assert struct.unpack("<i", payload)[0] == 0x777
    assert (out / "hot-experts.json").read_text() == json.dumps(pack, indent=1, sort_keys=True) + "\n"


def test_union_appearance_uses_per_row_probability_and_accepts_a_row_range():
    # One of sixty raw route slots with top-6 over ten rows: 1 expert selection
    # per 10 rows => p_row 0.1, not the per-slot 1/60 repeated 6*R times.
    assert hot.appearance(1, 60, 1) == pytest.approx(0.1)  # top-6*count/total = 0.1
    assert hot.appearance(1, 60, 5) == pytest.approx(1 - 0.9 ** 5)
    assert hot.appearance(1, 60, [5, 15]) == pytest.approx((1 - 0.9 ** 5 + 1 - 0.9 ** 15) / 2)
    assert hot.parse_rows("5-7") == [5, 6, 7]
    assert hot.parse_rows("15") == 15


def test_route_log_filters_top_p_masks_and_prefill_and_builds_k25_pack(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src", bits=(25, 3))
    log = tmp_path / "expert-routes-desk.jsonl"
    prefill = {"event": "expert_routes", "kind": "prefill", "layer": 0, "rows": 8,
               "topk": [[0, 1, 2, 3, 0, 1]]}
    masked = 4294967295
    records = [
        prefill,
        {"event": "expert_routes", "kind": "decode", "layer": 0, "rows": 2,
         "topk": [[0, 1, 2, masked, masked, -1], [0, 1, 2, -1, -1, -1]]},
        # weight 0 masks expert 3 even though its id is in range
        {"event": "expert_routes", "kind": "mtp_verify", "layer": 0, "rows": 1,
         "topk": [[0, 1, 3, -1, -1, -1]], "weights": [[0.4, 0.3, 0.0, 0.0, 0.0, 0.0]]},
        {"event": "expert_routes", "kind": "mtp_verify", "layer": 1, "rows": 2,
         "topk": [[2, 3, -1, -1, -1, -1], [2, 3, masked, masked, masked, masked]]},
    ]
    log.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    routing = hot.load_route_log([log], 2, 4)
    assert routing["top_p_filtered"] is True
    assert routing["counts"] == [[3, 3, 2, 0], [0, 0, 2, 2]]
    assert routing["wave_hits"] == [[2, 2, 1, 0], [0, 0, 1, 1]]
    assert routing["rows_by_layer"] == [3, 2]
    assert routing["waves_by_layer"] == [2, 1]
    assert routing["rows"] == 5 and routing["waves"] == 3
    assert routing["masked_routes"] == 18
    assert routing["skipped_kinds"] == {"prefill": 1}
    probabilities, meta = hot.hit_probabilities(routing)
    assert meta["hit_probability_model"] == "empirical_wave_union"
    assert probabilities[0] == pytest.approx([1.0, 1.0, 0.5, 0.0])

    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--route-log", log, "--source", source, "--k", 1,
        "--out", out, "--select-only")
    pack = json.loads((out / "hot-experts.json").read_text())
    assert pack["decoder_tiers"] == [25, 3]
    assert [(l["layer"], l["experts"], l["bits"]) for l in pack["layers_selected"]] == [
        (0, [0], {"gate": 25, "up": 25, "down": 25}),
        (1, [2], {"gate": 3, "up": 3, "down": 3}),
    ]
    assert pack["selection"]["route_source"] == "route_log"
    assert pack["selection"]["top_p_filtered"] is True
    assert pack["selection"]["hit_probability_model"] == "empirical_wave_union"
    assert pack["selection"]["masked_routes"] == 18
    assert pack["totals"]["estimated_spark_bytes_saved_per_wave"] > 0


def test_stats_expert_usage_is_marked_raw_pre_top_p(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src")
    stats = {"expert_usage": {"windows": {"total": {"decode_routed_rows": [6, 0, 0, 0, 0, 0, 0, 1]}}}}
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    routing = hot.load_routing(path, 2, 4)
    assert routing["route_source"] == "expert_usage_decode"
    assert routing["top_p_filtered"] is False
    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--counts", path, "--source", source, "--k", 1,
        "--out", out, "--select-only")
    pack = json.loads((out / "hot-experts.json").read_text())
    assert pack["selection"]["top_p_filtered"] is False
    assert pack["selection"]["hit_probability_model"] == "per_row_union"


def test_fetch_resolves_marker_shards_renamed_from_the_source_index(tmp_path, monkeypatch):
    source = fixture(tmp_path / "src")
    marker = fixture(tmp_path / "marker")
    # The desktop hybrid snapshot renames model-NNNNN to mia-NNNNN.
    for path in sorted(marker.glob("s-*.safetensors")):
        path.rename(path.with_name(path.name.replace("s-", "mia-")))
    index = json.loads((marker / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: v.replace("s-", "mia-") for k, v in index["weight_map"].items()}
    (marker / "model.safetensors.index.json").write_text(json.dumps(index))
    counts = counts_file(tmp_path, [[5, 1, 0, 0], [5, 1, 0, 0]])
    out = tmp_path / "pack"
    run(tmp_path, monkeypatch, "--counts", counts, "--source", source, "--marker-source", marker,
        "--k", 1, "--out", out)
    pack = json.loads((out / "hot-experts.json").read_text())
    assert pack["files"] and all(l["codebook_marker_value"] == 0x31 for l in pack["layers_selected"])
