"""Pure NumPy K2.5 (mul1) EXL3 trellis unpack/decode oracle tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "exl3_frac_oracle",
    Path(__file__).resolve().parents[1] / "reference/exl3_frac.py",
)
FRAC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FRAC)


def test_self_test_passes():
    assert FRAC.self_test() is True


def test_k25_geometry_and_ring_wrap():
    widths = FRAC.step_widths(FRAC.K25)
    ends = FRAC.ring_ends(FRAC.K25)
    assert widths.shape == (256,) and int(widths.sum()) == 640
    assert list(ends[:6]) == [2, 5, 7, 10, 12, 15]
    assert int(ends[-1]) == 640
    assert np.array_equal(ends, np.cumsum(widths))
    assert FRAC.tile_u16(FRAC.K25) == 40


def test_perm_is_bijection_matching_tensor_core_fragment_order():
    perm = FRAC.tile_perm()
    assert sorted(perm.tolist()) == list(range(256))
    # lane 0 (ring positions 0..7): column 0, rows 0,1,8,9 then column 8 same rows
    assert perm[:8].tolist() == [0, 16, 128, 144, 8, 24, 136, 152]


def test_scalar_bitstream_unpack_matches_ring_windows():
    rng = np.random.default_rng(11)
    words = rng.integers(0, 1 << 16, size=(2, 256), dtype=np.uint16)
    packed = FRAC.pack(words, FRAC.K25)
    assert packed.shape == (2, 40)
    unpacked = FRAC.unpack(packed, FRAC.K25)
    assert FRAC.is_tail_biting(unpacked, FRAC.K25)
    widths = FRAC.step_widths(FRAC.K25)
    ends = np.cumsum(widths)
    ring = int(ends[-1])
    for tile in range(2):
        bits = np.zeros(ring, dtype=np.uint8)
        pos = 0
        for i in range(256):
            d = int(widths[i])
            value = int(words[tile, i]) & ((1 << d) - 1)
            for b in range(d - 1, -1, -1):
                bits[pos] = (value >> b) & 1
                pos += 1
        for i in range(256):
            start = int(ends[i]) - 16
            value = 0
            for k in range(16):
                value = (value << 1) | int(bits[(start + k) % ring])
            assert int(unpacked[tile, i]) == value


def test_decode_inner_k25_mul1_shape_and_values():
    rng = np.random.default_rng(250)
    packed = rng.integers(0, 1 << 16, size=(2, 3, 40), dtype=np.uint16).view(np.int16)
    inner = FRAC.decode_inner(packed)
    assert inner.shape == (32, 48)
    windows = FRAC.unpack(packed.reshape(6, 40))
    ring_values = FRAC.decode(windows, "mul1")
    tiles = np.empty_like(ring_values)
    tiles[:, FRAC.tile_perm()] = ring_values
    expected = tiles.reshape(2, 3, 16, 16).transpose(0, 2, 1, 3).reshape(32, 48)
    np.testing.assert_array_equal(inner, expected.astype(np.float64))
    assert np.all(inner == inner.astype(np.float16).astype(np.float64))


def test_mul1_codebook_matches_reference_fmix():
    idx = np.array([0, 1, 0x1234, 0xFFFF], dtype=np.uint16)
    x = (idx.astype(np.uint64) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = sum((x >> np.uint64(s)) & np.uint64(0xFF) for s in (0, 8, 16, 24)).astype(np.float64)
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    expected = ((1024.0 + bsum) * k_inv + k_bias).astype(np.float16)
    np.testing.assert_array_equal(FRAC.decode(idx, "mul1"), expected)


def test_decode_inner_rejects_wrong_last_dim_and_tier():
    with pytest.raises(ValueError, match="does not match tier"):
        FRAC.decode_inner(np.zeros((1, 1, 40), dtype=np.int16), bits=3)
    with pytest.raises(ValueError, match="not 16 x bits"):
        FRAC.decode_inner(np.zeros((1, 1, 41), dtype=np.int16))
    with pytest.raises(ValueError, match="rank 3"):
        FRAC.decode_inner(np.zeros((40,), dtype=np.int16))


def test_pack_unpack_roundtrip_integer_tiers():
    rng = np.random.default_rng(3)
    for bits in (2, 3, 4):
        words = rng.integers(0, 1 << 16, size=(2, 256), dtype=np.uint16)
        packed = FRAC.pack(words, bits)
        assert packed.shape == (2, 16 * bits)
        unpacked = FRAC.unpack(packed, bits)
        assert FRAC.is_tail_biting(unpacked, bits)
        mask = (1 << bits) - 1
        np.testing.assert_array_equal(unpacked & mask, words & mask)
