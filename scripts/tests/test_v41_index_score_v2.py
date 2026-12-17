"""CPU reference checks for the V4.1 row-grouped index score kernel contract.

The device kernels are qualified bitwise against the original AOT kernel in
qualify-index-overlay.py. These tests independently model the decode, row
grouping, position-mode and mask algebra on the CPU so a contract drift is
caught without a GPU.
"""
import ast
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def f32_to_bf16_bits(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    exp = bits & np.uint32(0x7F800000)
    mant = bits & np.uint32(0x007FFFFF)
    nan = (exp == np.uint32(0x7F800000)) & (mant != np.uint32(0))
    return np.where(nan, np.uint16(0x7FC0), out)


def bf16_to_f32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def e8m0_scale(byte):
    byte = np.asarray(byte, dtype=np.uint8)
    special = np.uint32(0x00400000)  # 2**-127
    regular = byte.astype(np.uint32) << np.uint32(23)
    bits = np.where(byte == 0, special, regular).astype(np.uint32)
    return bits.view(np.float32)


def scaled_bf16_bits(level, scale):
    """Reference E2M1 level * E8M0 scale -> BF16 bits (0/255 handled explicitly)."""
    level = np.float32(level)
    byte = int(np.asarray(scale, dtype=np.uint8))
    if byte == 0:
        return f32_to_bf16_bits(np.float32(level * np.float32(2.0**-127)))
    if byte == 255:
        if level == 0:
            return np.uint16(0x7FC0)
        return np.uint16(0xFF80 if level < 0 else 0x7F80)
    with np.errstate(invalid="ignore", over="ignore"):
        return f32_to_bf16_bits(np.float32(level * e8m0_scale(byte)))


def decode_pair(data, scales, base, sfbase, column):
    """Reference _pair: decode one packed byte pair to BF16 bits."""
    byte = int(data[base + column // 2])
    lo_code = byte & 15
    hi_code = (byte >> 4) & 15
    lo = np.float32(E2M1[lo_code & 7] * (-1.0 if lo_code & 8 else 1.0))
    hi = np.float32(E2M1[hi_code & 7] * (-1.0 if hi_code & 8 else 1.0))
    scale = int(scales[sfbase + int(column) // 32])
    out_lo = scaled_bf16_bits(lo, scale)
    out_hi = scaled_bf16_bits(hi, scale)
    return np.uint32(out_lo) | (np.uint32(out_hi) << np.uint32(16))


def decode_plane_qbf16(packed, scales):
    """Reference prepare-kernel decoded BF16 plane [rows,32,128]."""
    rows, heads, _ = packed.shape
    out = np.empty((rows, heads, 128), dtype=np.uint16)
    for r in range(rows):
        for h in range(heads):
            for pair in range(64):
                bits = decode_pair(packed[r, h], scales[r, h], 0, 0, pair * 2)
                out[r, h, 2 * pair] = bits & 0xFFFF
                out[r, h, 2 * pair + 1] = bits >> 16
    return out


def decode_plane_packed(packed, scales):
    """Independent vectorized decode of packed Q straight to BF16 bits."""
    rows, heads, _ = packed.shape
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(rows, heads, 128)
    levels = E2M1[codes & 7]
    signed = np.where(codes & 8 != 0, -levels, levels).astype(np.float32)
    scale_bytes = np.repeat(scales, 32, axis=-1)
    out = np.empty(codes.shape, dtype=np.uint16)
    special = scale_bytes == 0
    overflow = scale_bytes == 255
    normal = ~(special | overflow)
    with np.errstate(invalid="ignore", over="ignore"):
        if np.any(normal):
            out[normal] = f32_to_bf16_bits(np.float32(
                signed[normal] * e8m0_scale(scale_bytes[normal])))
        if np.any(special):
            out[special] = f32_to_bf16_bits(np.float32(
                signed[special] * np.float32(2.0**-127)))
    if np.any(overflow):
        out[overflow] = np.where(
            signed[overflow] == 0, np.uint16(0x7FC0),
            np.where(signed[overflow] < 0, np.uint16(0xFF80), np.uint16(0x7F80)))
    return out


def all_scale_bytes(shape):
    n = int(np.prod(shape))
    return ((np.arange(n, dtype=np.int64) * 73 + 41) % 256).astype(np.uint8).reshape(shape)


def test_q_bf16_decode_matches_pair_decode_for_all_e8m0_bytes():
    rng = np.random.default_rng(7)
    packed = rng.integers(0, 256, size=(2, 32, 64), dtype=np.uint8)
    scales = all_scale_bytes((2, 32, 4))
    assert set(np.unique(scales).tolist()) == set(range(256))
    assert np.array_equal(decode_plane_qbf16(packed, scales), decode_plane_packed(packed, scales))
    # Every nibble value and the critical scale bytes round identically through both paths.
    for value in range(256):
        for scale in (0, 1, 127, 254, 255):
            byte_data = np.array([value], dtype=np.uint8)
            scale_data = np.array([scale], dtype=np.uint8)
            bits = decode_pair(byte_data, scale_data, 0, 0, 0)
            lo = int(bits & 0xFFFF)
            hi = int(bits >> 16)
            direct_lo = scaled_bf16_bits(np.float32(
                E2M1[value & 7] * (-1.0 if value & 8 else 1.0)), scale)
            direct_hi = scaled_bf16_bits(np.float32(
                E2M1[(value >> 4) & 7] * (-1.0 if value & 128 else 1.0)), scale)
            assert lo == int(direct_lo)
            assert hi == int(direct_hi)


def score_rows(q_bits, weights_bits, key_bits, causal):
    with np.errstate(invalid="ignore", over="ignore"):
        return _score_rows(q_bits, weights_bits, key_bits, causal)


def _score_rows(q_bits, weights_bits, key_bits, causal):
    """Reference BF16-staged score; same data path for packed and q_bf16 Q."""
    rows, heads, dims = q_bits.shape
    keys = key_bits.shape[0]
    assert heads == 32 and dims == 128 and len(causal) == rows
    q = bf16_to_f32(q_bits)
    keys_f = bf16_to_f32(key_bits)
    weights = bf16_to_f32(weights_bits)
    with np.errstate(invalid="ignore", over="ignore"):
        acc = np.zeros((rows, keys, heads), dtype=np.float32)
        for tile in range(8):
            part = np.zeros_like(acc)
            for d in range(16):
                product = np.multiply(
                    q[:, None, :, tile * 16 + d],
                    keys_f[None, :, None, tile * 16 + d],
                )
                part = np.add(part, product)
            acc = np.add(acc, part)
        dot = bf16_to_f32(f32_to_bf16_bits(acc))
        relu = np.where(np.isnan(dot), dot, np.where(dot < 0, np.float32(0.0), dot))
        head_values = bf16_to_f32(f32_to_bf16_bits(np.multiply(
            relu, weights[:, None, :])))
        # Same 4-pair x 4-chunk head-sum tree as the kernel: head = chunk*8 +
        # pair*2 + h; chunk tree then pair tree then h=0+h=1.
        v = head_values.reshape(rows, keys, 4, 4, 2)
        chunk_tree = (
            np.add(v[:, :, 0, :, :], v[:, :, 2, :, :])
            + np.add(v[:, :, 1, :, :], v[:, :, 3, :, :])
        )
        pair_tree = (
            np.add(chunk_tree[:, :, 0, :], chunk_tree[:, :, 2, :])
            + np.add(chunk_tree[:, :, 1, :], chunk_tree[:, :, 3, :])
        )
        out = bf16_to_f32(f32_to_bf16_bits(np.add(pair_tree[:, :, 0], pair_tree[:, :, 1])))
        index = np.arange(keys, dtype=np.int64)[None, :]
        valid = index < np.asarray(causal, dtype=np.int64)[:, None]
        return np.where(valid, out, np.float32(-np.inf)).astype(np.float32)

def mode_positions(width, rows, flags, begin, positions, blocks, selection_lengths, max_length, causal):
    """CPU model of the v2 position, active-count and row-bound algebra."""
    out = np.full((rows, width), -1, dtype=np.int64)
    active_count = width
    if flags & 2 and not (flags & 8):
        count_t = max(0, min(width, max_length - begin))
        active_count = min(active_count, count_t)
    for r in range(rows):
        for col in range(width):
            if flags & 8:
                end = int(selection_lengths[r])
                block = int(blocks[r, col // 8])
                if block < 0 or block >= 131072 or end > 1048576:
                    continue
                pos = block * 8 + col % 8
                if pos < end and pos < causal[r]:
                    out[r, col] = pos
                continue
            if col >= active_count:
                continue
            if flags & 1:
                pos = begin + col
            else:
                pos = int(positions[r, col])
            if pos < 0 or pos >= 1 << 63:
                continue
            if flags & 1 and flags & 4 and not flags & 8:
                if begin + (col // 64) * 64 >= int(selection_lengths[r]):
                    continue
            if pos >= causal[r]:
                continue
            out[r, col] = pos
    return out

def test_position_modes_match_explicit_oracle():
    width, rows, begin = 128, 4, 7
    positions_old = np.tile(begin + np.arange(width, dtype=np.int64), (rows, 1))
    causal = np.array([20, 44, 70, 120], dtype=np.int64)
    old_valid = positions_old < causal[:, None]
    expected_plain = np.where(old_valid, positions_old, -1)
    partial_active = 41
    expected_partial = expected_plain.copy()
    expected_partial[:, partial_active:] = -1
    cases = [
        (1, None, None, None, None, causal, expected_plain),
        (1 | 4, None, None, causal, None, causal, expected_plain),
        (1 | 2, None, None, None, begin + partial_active, causal, expected_partial),
        (0, positions_old, None, causal, None, causal, expected_plain),
    ]
    for flags, pos, blocks, sel, max_len, row_causal, expected in cases:
        model = mode_positions(width, rows, flags, begin if flags & 1 else 0,
                               positions_old if not flags & 1 else None, blocks,
                               sel, max_len, row_causal)
        assert np.array_equal(model, expected), flags
    blocks = np.full((rows, 16), -1, dtype=np.int32)
    blocks[:, 0] = 0
    blocks[:, 1] = 3
    blocks[:, 2] = 131072
    ends = np.array([40 + r * 10 for r in range(rows)], dtype=np.int64)
    exp = np.full((rows, width), -1, dtype=np.int64)
    for r in range(rows):
        for col in range(width):
            blk = int(blocks[r, col // 8])
            if 0 <= blk < 131072:
                pos = blk * 8 + col % 8
                if pos < ends[r]:
                    exp[r, col] = pos
    got = mode_positions(width, rows, 8, 0, None, blocks, ends, None, ends)
    assert np.array_equal(got, exp)

def test_shared_key_row_groups_match_per_row_scores():
    """Rows 1..8 and 16 produce the same per-row bits under Y=1/2/4/8 slicing."""
    rng = np.random.default_rng(11)
    rows, keys = 16, 2
    q_packed = rng.integers(0, 256, size=(rows, 32, 64), dtype=np.uint8)
    q_scales = all_scale_bytes((rows, 32, 4))
    q_bits = decode_plane_packed(q_packed, q_scales)
    key_packed = rng.integers(0, 256, size=(keys, 32, 64), dtype=np.uint8)
    key_scales = all_scale_bytes((keys, 32, 4))
    key_bits = decode_plane_packed(key_packed, key_scales)[:, 0, :]
    weights = f32_to_bf16_bits(rng.normal(size=(rows, 32)).astype(np.float32))
    causal = np.array([0, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2], dtype=np.int64)
    for count in (1, 2, 3, 4, 5, 6, 7, 8, 16):
        q = q_bits[:count]
        w = weights[:count]
        bounds = causal[:count]
        full = score_rows(q, w, key_bits, bounds)
        for row_group in (1, 2, 4, 8):
            grouped = np.concatenate([
                score_rows(q[start:start + row_group], w[start:start + row_group],
                           key_bits, bounds[start:start + row_group])
                for start in range(0, count, row_group)
            ], axis=0)
            assert np.array_equal(full.view(np.uint32), grouped.view(np.uint32)), (
                count, row_group)

def test_cute_kernel_signature_matches_frozen_abi():
    source = ROOT / "third_party/sparkinfer/b12x/attention/dsa_indexer/_v41_overlay.py"
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "V41OverlayScoreR")
    call = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
    names = [arg.arg for arg in call.args.args][1:]
    expected = ("q qs q_bf16 weights keys ks pages lengths metadata positions "
                "selection_lengths max_length output proposals ps rows width count slots "
                "stride capacity proposal_capacity row_group flags begin stream").split()
    assert names == expected
