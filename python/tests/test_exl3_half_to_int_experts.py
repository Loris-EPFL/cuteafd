"""Native K2.5 keep mode of exl3_half_to_int_experts.py (no CUDA/exllamav3)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/hf/exl3_half_to_int_experts.py"


def write_header_shard(path: Path, tensors):
    header, offset = {}, 0
    for name, (dtype, shape, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    blob = len(raw).to_bytes(8, "little") + raw + b"\x00" * offset
    path.write_bytes(blob)
    return blob


def run(src, dst):
    return subprocess.run([sys.executable, str(SCRIPT), str(src), str(dst), "--keep-half-int"],
                          text=True, capture_output=True)


def test_keep_half_int_copies_shard_byte_identically_without_cuda(tmp_path):
    src = tmp_path / "src.safetensors"
    dst = tmp_path / "dst.safetensors"
    stem = "layers.18.ffn.experts.0.w1"
    blob = write_header_shard(src, {
        f"{stem}.trellis": ("I16", [1, 1, 40], 80),
        f"{stem}.suh": ("F16", [16], 32),
        f"{stem}.svh": ("F16", [16], 32),
        f"{stem}.mul1": ("I32", [], 4),
    })
    result = run(src, dst)
    assert result.returncode == 0, result.stderr
    assert "kept 1 K2.5 mul1" in result.stdout
    assert dst.read_bytes() == blob


def test_keep_half_int_rejects_converted_shape_and_missing_marker(tmp_path):
    for name, shape, marker in (("converted", 48, "mul1"), ("missing-marker", 40, None)):
        src = tmp_path / f"{name}.safetensors"
        stem = "layers.18.ffn.experts.0.w1"
        tensors = {
            f"{stem}.trellis": ("I16", [1, 1, shape], shape * 2),
            f"{stem}.suh": ("F16", [16], 32),
            f"{stem}.svh": ("F16", [16], 32),
        }
        if marker:
            tensors[f"{stem}.{marker}"] = ("I32", [], 4)
        write_header_shard(src, tensors)
        result = run(src, tmp_path / f"{name}.out.safetensors")
        assert result.returncode != 0
        if name == "converted":
            assert "expected a K2.5 40-uint16 trellis" in result.stderr
        else:
            assert "requires the" in result.stderr and ".mul1 marker" in result.stderr
