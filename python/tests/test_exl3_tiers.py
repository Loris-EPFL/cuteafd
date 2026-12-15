"""K2.5 (tier 25) helpers and EXL3 AOT bridge/info contracts (no CUDA)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest

from cuteafd_runtime.exl3_tiers import (
    K25, actual_bits, k2, parse_tier_tag, resolve_prefill_warp_specialized,
    tier_from_bits_per_weight, tier_from_trellis_last_dim, tier_tag, tier_tag_for,
    tile_bytes, tile_u16, tile_u32, validate_tier, validate_tiers,
)

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python/tools/aot/export_b12x_exl3_aot.py"


def exporter():
    spec = importlib.util.spec_from_file_location("exl3_export_tiers_test", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"_pinned_sparkinfer": ModuleType("_pinned_sparkinfer")}):
        spec.loader.exec_module(module)
    return module


def test_k25_geometry_and_tier_tags():
    assert K25 == 25
    assert k2(25) == 5 and actual_bits(25) == 2.5
    assert (tile_u16(25), tile_u32(25), tile_bytes(25)) == (40, 20, 80)
    assert (tile_u16(3), tile_u32(3), tile_bytes(3)) == (48, 24, 96)
    assert tier_tag(25) == "2h" and tier_tag(3) == "3"
    assert tier_tag_for([25, 3]) == "2h3"
    assert tier_tag_for([2, 3]) == "23"
    assert parse_tier_tag("2h3") == (25, 3)
    assert parse_tier_tag("23") == (2, 3)
    assert parse_tier_tag("46") == (4, 6)
    assert parse_tier_tag("25") == (2, 5)
    for bad in ("2x", "h2", "2hx", "7"):
        with pytest.raises(ValueError):
            parse_tier_tag(bad)


def test_k25_tier_validation_requires_mul1_and_real_bit_order():
    assert validate_tiers([25, 3], {2, 3, 25}, codebook="mul1") == (25, 3)
    assert validate_tiers([2, 3], {2, 3}, codebook="mcg") == (2, 3)
    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        validate_tiers([25, 3], {2, 3, 25}, codebook="mcg")
    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        validate_tier(25, {2, 3, 25}, codebook="3inst")
    with pytest.raises(ValueError, match="ascending"):
        validate_tiers([3, 25], {2, 3, 25}, codebook="mul1")
    with pytest.raises(ValueError):
        validate_tiers([25, 25], {2, 3, 25}, codebook="mul1")
    with pytest.raises(ValueError):
        validate_tiers([25, 3], {2, 3}, codebook="mul1")
    with pytest.raises(ValueError):
        validate_tier(True, {2, 3, 25}, codebook="mul1")


def test_k25_prefill_resolves_cooperative_by_default_and_ws_on_request():
    assert resolve_prefill_warp_specialized([2, 3], True, env={}) is True
    assert resolve_prefill_warp_specialized([25, 3], True, env={}) is False
    assert resolve_prefill_warp_specialized([25, 3], False, env={}) is False
    assert resolve_prefill_warp_specialized(
        [25, 3], True, env={"CUTEAFD_V41_K25_PREFILL": "ws"}) is True
    with pytest.raises(ValueError, match="CUTEAFD_V41_K25_PREFILL"):
        resolve_prefill_warp_specialized(
            [25, 3], True, env={"CUTEAFD_V41_K25_PREFILL": "other"})


def test_trellis_header_tier_derivation_and_storage_map_values():
    assert tier_from_trellis_last_dim(40, mul1=True) == 25
    with pytest.raises(ValueError, match="requires a .mul1"):
        tier_from_trellis_last_dim(40, mul1=False)
    assert tier_from_trellis_last_dim(48, mul1=True) == 3
    assert tier_from_trellis_last_dim(32, mul1=False) == 2
    assert tier_from_bits_per_weight(25) == 25
    assert tier_from_bits_per_weight(2.5) == 25
    assert tier_from_bits_per_weight(3) == 3
    with pytest.raises(ValueError):
        tier_from_bits_per_weight(2.9)


def test_bridge_info_words_carry_tier_25(tmp_path):
    manifest = {
        "compute": [12, 0], "sms": 188, "blocks_per_sm": 1, "capacity": 16,
        "hidden": 5120, "intermediate": 2304, "experts": 384, "top_k": 6,
        "bits": [25, 3], "codebook": "mul1", "output_dtype": "bf16",
        "objects": [
            {"label": "v41_exl3_core", "wrapper": "wrap_core", "parameters": []},
            {"label": "v41_exl3_sum", "wrapper": "wrap_sum", "parameters": []},
        ],
    }
    exporter().write_bridge(tmp_path, manifest)
    bridge = (tmp_path / "v41_exl3_bridge.cc").read_text()
    assert "2,5120,2304,384,16,6,2,0,0,0,0,25,3,0,0,2" in bridge


def test_python_expert_loader_rejects_k25_snapshot_clearly(tmp_path):
    from cuteafd_runtime.exl3_experts import validate_exl3_expert_snapshot

    snapshot = tmp_path / "k25"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"deepseek_v4",'
        '"quantization_config":{"quant_method":"exl3","bits":2.5,"codebook":"mul1"}}')
    with pytest.raises(ValueError, match="K2.5.*served by the Rust loader"):
        validate_exl3_expert_snapshot(snapshot)
    (snapshot / "config.json").write_text('{"model_type":"deepseek_v4",'
        '"quantization_config":{"quant_method":"exl3","bits":3,"codebook":"mcg",'
        '"tensor_storage":{"m":{"bits_per_weight":25}}}}')
    with pytest.raises(ValueError, match="K2.5.*served by the Rust loader"):
        validate_exl3_expert_snapshot(snapshot)


def test_mcg_projection_metadata_generator_rejects_k25_without_mul1():
    from cuteafd_runtime.exl3_quantizer import _generated_projection_tensors

    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        _generated_projection_tensors("expert.w1", 128, 256, bits=25)
    shapes = {tensor.name: tensor.shape for tensor in _generated_projection_tensors(
        "expert.w1", 128, 256, bits=3)}
    assert shapes["expert.w1.trellis"] == (8, 16, 48)


def test_tp4_layout_accounting_never_truncates_k25_trellis_to_k2():
    from types import SimpleNamespace
    from cuteafd_runtime.exl3_quantizer import strict_tp4_source_layout

    shape = SimpleNamespace(hidden_size=128, intermediate_size=512, experts=1, total_layers=1)
    generated = (SimpleNamespace(name="layers.0.ffn.experts.0.w1.trellis",
                                 shape=(8, 32, 40), nbytes=8 * 32 * 40 * 2),)
    plan = SimpleNamespace(shape=shape, generated_tensors=generated)
    with pytest.raises(ValueError, match="invalid integer tier"):
        strict_tp4_source_layout(plan)


def test_bridge_and_export_reject_k25_without_mul1(tmp_path):
    base = {
        "compute": [12, 0], "sms": 188, "blocks_per_sm": 1, "capacity": 16,
        "hidden": 5120, "intermediate": 2304, "experts": 384, "top_k": 6,
        "bits": [25, 3], "output_dtype": "bf16",
        "objects": [
            {"label": "v41_exl3_core", "wrapper": "wrap_core", "parameters": []},
            {"label": "v41_exl3_sum", "wrapper": "wrap_sum", "parameters": []},
        ],
    }
    module = exporter()
    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        module.write_bridge(tmp_path, base)
    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        module.write_bridge(tmp_path, {**base, "codebook": "mcg"})
    with pytest.raises(ValueError, match="ascending"):
        module.write_bridge(tmp_path, {**base, "bits": [3, 25], "codebook": "mul1"})
    with pytest.raises(ValueError, match="requires the mul1 codebook"):
        module.export(Path("/unused"), intermediate=128, experts=2, capacity=1,
                      bits=(25, 3), routing="auto", codebook="mcg")
