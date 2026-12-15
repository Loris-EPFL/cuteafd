import importlib.util
import json
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOL = Path(__file__).resolve().parents[2] / "python/tools/hf/compose_v41_exl3_hybrid.py"
spec = importlib.util.spec_from_file_location("compose_v41_exl3_hybrid", TOOL)
compose_mod = importlib.util.module_from_spec(spec)
sys.modules["compose_v41_exl3_hybrid"] = compose_mod
spec.loader.exec_module(compose_mod)

LAYERS, EXPERTS = 2, 4


def write_shard(path, tensors):
    """tensors: {name: (dtype, shape, bytes)}; returns the header dict."""
    header, off = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, data in tensors.values():
            f.write(data)
    return header


def read_shard(path):
    blob = Path(path).read_bytes()
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    return header, blob[8 + hlen:], blob


@pytest.fixture
def sources(tmp_path):
    off = tmp_path / "official"
    off.mkdir()
    (off / "config.json").write_text(json.dumps(
        {"text_config": {"num_hidden_layers": LAYERS, "n_routed_experts": EXPERTS}}))
    dense = {"layers.0.attn.wq_a.weight": ("F8_E4M3", [2, 2], b"\x01\x02\x03\x04"),
             "head.weight": ("BF16", [1, 2], b"\x05\x06\x07\x08"),
             "mtp.0.ffn.experts.0.w1.weight": ("I8", [2], b"\x09\x0a")}
    experts = {f"layers.{l}.ffn.experts.{e}.w{w}.{k}": ("I8", [2], b"\xaa\xbb")
               for l in range(LAYERS) for e in range(EXPERTS) for w in (1, 2, 3) for k in ("weight", "scale")}
    write_shard(off / "model-00001-of-00003.safetensors", {**dense, **experts})
    engram = {"layers.1.engram.embed.weight": ("F8_E4M3", [2, 2], b"\x11" * 4),
              "layers.1.engram.embed.scale": ("F8_E8M0", [2, 1], b"\x12\x13"),
              "layers.1.engram.k_weight": ("BF16", [1], b"\x14\x15")}
    write_shard(off / "model-00047-of-00048.safetensors", engram)
    index = {n: "model-00001-of-00003.safetensors" for n in {**dense, **experts}}
    index.update({n: "model-00047-of-00048.safetensors" for n in engram})
    (off / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    mia = tmp_path / "mia"
    mia.mkdir()
    exl3, mia_index = {}, {}
    for l in range(LAYERS):
        for e in range(EXPERTS):
            for w in (1, 2, 3):
                stem = f"layers.{l}.ffn.experts.{e}.w{w}"
                exl3[f"{stem}.trellis"] = ("I16", [1, 1, 48], b"\x00" * 96)
                exl3[f"{stem}.suh"] = ("F16", [16], b"\x3c\x00" * 16)
                exl3[f"{stem}.svh"] = ("F16", [16], b"\x3c\x01" * 16)
                exl3[f"{stem}.mul1"] = ("I32", [], struct.pack("<i", -2082680531))
    mia_dense = {"head.trellis": ("I16", [1, 1, 96], b"\x00" * 192)}
    write_shard(mia / "model-00001-of-00002.safetensors", {**exl3, **mia_dense})
    write_shard(mia / "model-00002-of-00002.safetensors", {"vision.x.weight": ("BF16", [1], b"\x00\x00")})
    storage = {f"layers.{l}.ffn.experts.{e}.w{w}": {"bits_per_weight": 3}
               for l in range(LAYERS) for e in range(EXPERTS) for w in (1, 2, 3)}
    (mia / "quantization_config.json").write_text(json.dumps(
        {"quant_method": "exl3", "bits": 2.9, "codebook": "mul1", "tensor_storage": storage}))
    mia_map = {n: "model-00001-of-00002.safetensors" for n in {**exl3, **mia_dense}}
    mia_map["vision.x.weight"] = "model-00002-of-00002.safetensors"
    (mia / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mia_map}))
    return off, mia


def run(tmp_path, sources, role, keep_half_int=False):
    off, mia = sources
    args = SimpleNamespace(role=role, model_id="local/test", hub_dir=str(tmp_path / f"hub-{role}"),
                           mia_source=str(mia), official_repo=None, official_rev=None,
                           official_dir=str(off), engram_dir=str(off), reuse_dir=None,
                           keep_half_int=keep_half_int)
    rev = compose_mod.compose(args)
    return Path(args.hub_dir) / "models--local--test" / "snapshots" / rev, rev


def write_mia_k25(mia):
    """Rewrite the Mia fixture with a K2.5 layer 0 and a K3 layer 1."""
    exl3, storage = {}, {}
    for layer in range(LAYERS):
        last = 40 if layer == 0 else 48
        declared = 2.5 if layer == 0 else 3
        for expert in range(EXPERTS):
            for w in (1, 2, 3):
                stem = f"layers.{layer}.ffn.experts.{expert}.w{w}"
                exl3[f"{stem}.trellis"] = ("I16", [1, 1, last], b"\x00" * (2 * last))
                exl3[f"{stem}.suh"] = ("F16", [16], b"\x3c\x00" * 16)
                exl3[f"{stem}.svh"] = ("F16", [16], b"\x3c\x01" * 16)
                exl3[f"{stem}.mul1"] = ("I32", [], struct.pack("<i", -2082680531))
                storage[stem] = {
                    "quant_format": "exl3",
                    "bits_per_weight": declared,
                    "stored_tensors": {f"{stem}.trellis": {"shape": [1, 1, last], "torch_dtype": "int16"}},
                }
    exl3["head.trellis"] = ("I16", [1, 1, 96], b"\x00" * 192)
    write_shard(mia / "model-00001-of-00002.safetensors", exl3)
    (mia / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3", "bits": 2.9, "codebook": "mul1",
        "tensor_storage": {**storage, "layers.0.attn.q_proj": {"bits_per_weight": 3}},
    }))
    index = {name: "model-00001-of-00002.safetensors" for name in exl3}
    index["vision.x.weight"] = "model-00002-of-00002.safetensors"
    (mia / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def test_index_partition_and_config(tmp_path, sources):
    snap, rev = run(tmp_path, sources, "coordinator")
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((snap / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "exl3"
    assert cfg["quantization_config"]["codebook"] == "mul1"
    assert cfg["quantization_config"] == {"quant_method": "exl3", "bits": 2.9, "codebook": "mul1"}
    assert "tensor_storage" in json.loads((snap / "quantization_config.json").read_text())
    routed = re.compile(r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.(weight|scale)$")
    assert not any(routed.match(n) for n in index), "native backbone experts must be dropped"
    assert index["mtp.0.ffn.experts.0.w1.weight"].startswith("model-dense-")
    assert index["head.weight"].startswith("model-dense-")
    assert index["layers.1.engram.embed.weight"] == "model-00047-of-00048.safetensors"
    assert index["layers.1.engram.k_weight"] == "model-00047-of-00048.safetensors"
    exl3 = [n for n in index if re.search(r"\.(trellis|suh|svh|mul1)$", n) and ".experts." in n]
    assert len(exl3) == 4 * 3 * EXPERTS * LAYERS
    assert all(index[n] == "mia-00001-of-00002.safetensors" for n in exl3)
    assert "head.trellis" not in index and "vision.x.weight" not in index


def test_dense_shard_matches_official_bytes(tmp_path, sources):
    snap, _ = run(tmp_path, sources, "coordinator")
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    header, body, _ = read_shard(snap / index["head.weight"])
    lo, hi = header["head.weight"]["data_offsets"]
    assert body[lo:hi] == b"\x05\x06\x07\x08"
    assert header["head.weight"]["dtype"] == "BF16" and header["head.weight"]["shape"] == [1, 2]


def test_stub_has_real_header_and_markers_only(tmp_path, sources):
    off, mia = sources
    snap, _ = run(tmp_path, sources, "coordinator")
    stub = snap / "mia-00001-of-00002.safetensors"
    real = mia / "model-00001-of-00002.safetensors"
    assert stub.stat().st_size == real.stat().st_size
    sh, _, sblob = read_shard(stub)
    rh, _, rblob = read_shard(real)
    assert sh == rh
    (hlen,) = struct.unpack("<Q", sblob[:8])
    base = 8 + hlen
    for name, meta in rh.items():
        lo, hi = meta["data_offsets"]
        got, want = sblob[base + lo:base + hi], rblob[base + lo:base + hi]
        if name.endswith((".mul1", ".suh", ".svh")):
            assert got == want, name
        else:
            assert got == b"\x00" * (hi - lo), name


def test_spark_role_links_real_shards_and_same_revision(tmp_path, sources):
    csnap, crev = run(tmp_path, sources, "coordinator")
    ssnap, srev = run(tmp_path, sources, "spark")
    assert crev == srev
    off, mia = sources
    assert (ssnap / "mia-00001-of-00002.safetensors").read_bytes() == (mia / "model-00001-of-00002.safetensors").read_bytes()
    assert not list(ssnap.glob("model-dense-*"))


def test_wrong_expert_count_is_refused(tmp_path, sources):
    off, mia = sources
    index = json.loads((mia / "model.safetensors.index.json").read_text())
    index["weight_map"].pop("layers.0.ffn.experts.0.w1.mul1")
    (mia / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit):
        run(tmp_path, sources, "coordinator")


def test_keep_half_int_keeps_k25_shards_and_declares_tier_25(tmp_path, sources):
    off, mia = sources
    write_mia_k25(mia)
    snap, rev = run(tmp_path, sources, "coordinator", keep_half_int=True)
    quant = json.loads((snap / "quantization_config.json").read_text())
    assert set(quant["tensor_storage"]) == {
        f"layers.{layer}.ffn.experts.{expert}.w{w}"
        for layer in range(LAYERS) for expert in range(EXPERTS) for w in (1, 2, 3)
    }
    for name, entry in quant["tensor_storage"].items():
        expected = 25 if name.startswith("layers.0.") else 3
        assert entry["bits_per_weight"] == expected, name
    cfg = json.loads((snap / "config.json").read_text())
    assert "tensor_storage" not in cfg["quantization_config"]
    assert cfg["quantization_config"]["codebook"] == "mul1"
    # Coordinator stubs keep the real 40-uint16 header and marker payloads.
    header, _, _ = read_shard(snap / "mia-00001-of-00002.safetensors")
    assert header["layers.0.ffn.experts.0.w1.trellis"]["shape"] == [1, 1, 40]
    assert header["layers.1.ffn.experts.0.w1.trellis"]["shape"] == [1, 1, 48]
    ssnap, srev = run(tmp_path, sources, "spark", keep_half_int=True)
    assert srev == rev
    assert (ssnap / "mia-00001-of-00002.safetensors").read_bytes() == \
        (mia / "model-00001-of-00002.safetensors").read_bytes()


def test_keep_half_int_rejects_k25_without_mul1_marker(tmp_path, sources):
    # A source with no K2.5 shard cannot be composed in keep mode.
    with pytest.raises(SystemExit, match="requires K2.5"):
        run(tmp_path / "plain", sources, "coordinator", keep_half_int=True)
    off, mia = sources
    write_mia_k25(mia)
    reader = compose_mod.LocalReader(mia)
    storage = {"layers.0.ffn.experts.0.w1": {"bits_per_weight": 25}}
    token = type("Keep", (), {"match": lambda self, name: compose_mod.re.match(r"^layers\.(\d+)\.", name)})()
    with pytest.raises(SystemExit, match="requires a .mul1"):
        compose_mod.declare_half_int_storage(
            reader, {"layers.0.ffn.experts.0.w1.trellis": "model-00001-of-00002.safetensors"},
            storage, token, EXPERTS, LAYERS)
