"""Pure NumPy EXL3 trellis oracle, including the half-integer K2.5 (MUL1) ring.

Port of ExLlamaV3 ``tests/testlib/trellis.py`` geometry and codebooks for the
mixed ``trellis`` tiles stored in safetensors as I16 ``[K/16, N/16, 40]`` for
K2.5 (tier code 25). Integer K (16*K uint16 per tile) is supported with the
same unpacker and the MCG/3INST/MUL1 codebooks. No CUDA, torch, extension or
B12x kernel is imported.
"""

from __future__ import annotations

import numpy as np

K25 = 25
FRAC_MASK = 0xAAAA
CODEBOOKS = ("3inst", "mcg", "mul1")


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise ValueError(f"EXL3 tier must be an integer tier code, got {bits!r}")
    if bits == K25:
        return bits
    if 1 <= bits <= 8:
        return bits
    raise ValueError(f"unsupported EXL3 tier {bits!r}")


def step_widths(bits: int) -> np.ndarray:
    """(256,) D(i) bits each ring position adds."""
    bits = _validate_bits(bits)
    if bits == K25:
        return np.array([2 + ((FRAC_MASK >> (i & 15)) & 1) for i in range(256)],
                        dtype=np.int64)
    return np.full(256, bits, dtype=np.int64)


def ring_ends(bits: int) -> np.ndarray:
    """(256,) S(i), the ring bit one past weight i's window."""
    bits = _validate_bits(bits)
    if bits == K25:
        positions = np.arange(256, dtype=np.int64)
        return (positions >> 1) * 5 + 2 + 3 * (positions & 1)
    return np.arange(1, 257, dtype=np.int64) * bits


def tile_u16(bits: int) -> int:
    bits = _validate_bits(bits)
    return 40 if bits == K25 else 16 * bits


def tile_perm() -> np.ndarray:
    """(256,) row-major 16x16 tile element held by ring position i."""
    perm = np.empty(256, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if j & 2 else 0)
            c = t // 4 + (8 if j & 4 else 0)
            perm[t * 8 + j] = r * 16 + c
    return perm


def _f16_bits(u: np.ndarray) -> np.ndarray:
    return u.astype(np.uint16).view(np.float16)


def decode(idx, codebook: str = "mul1") -> np.ndarray:
    """fp16 codebook value of every 16-bit window index."""
    x = np.asarray(idx).astype(np.int64) & 0xFFFF
    x = x.astype(np.uint64)
    mask = np.uint64(0xFFFFFFFF)
    if codebook in ("3inst", "mcg"):
        if codebook == "3inst":
            x = (x * np.uint64(89226354) + np.uint64(64248484)) & mask
        else:
            x = (x * np.uint64(0xCBAC1FED)) & mask
        x = (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
        lo = _f16_bits(x & np.uint64(0xFFFF)).astype(np.float64)
        hi = _f16_bits(x >> np.uint64(16)).astype(np.float64)
        return (lo + hi).astype(np.float16)
    if codebook != "mul1":
        raise ValueError(f"unknown EXL3 codebook {codebook!r}")
    x = (x * np.uint64(0x83DCD12D)) & mask
    bsum = sum((x >> np.uint64(s)) & np.uint64(0xFF)
               for s in (0, 8, 16, 24)).astype(np.int64)
    h = (1024 + bsum).astype(np.float64)
    k_inv = float(_f16_bits(np.array(0x1EEE)))
    k_bias = float(_f16_bits(np.array(0xC931)))
    return (h * k_inv + k_bias).astype(np.float16)


def _ring_bits(packed: np.ndarray) -> np.ndarray:
    """(T, words) uint16 pairs -> (T, 16*words) ring bits MSB first."""
    p = np.ascontiguousarray(packed).view(np.uint16).astype(np.uint32)
    tiles, words = p.shape
    u32 = p[:, 0::2] | (p[:, 1::2] << 16)
    be = u32.astype(">u4").view(np.uint8).reshape(tiles, words * 2)
    return np.unpackbits(be, axis=1)


def unpack(packed, bits: int | None = None, chunk: int = 2048) -> np.ndarray:
    """(..., 16*K) packed tiles -> (..., 256) uint16 windows in ring order."""
    packed = np.asarray(packed)
    if bits is None:
        last = packed.shape[-1] if packed.ndim else 0
        if last == 40:
            bits = K25
        elif last and last % 16 == 0:
            bits = last // 16
        else:
            raise ValueError(f"cannot infer EXL3 tier from last dim {last}")
    bits = _validate_bits(bits)
    expected = tile_u16(bits)
    flat = packed.reshape(-1, packed.shape[-1])
    if flat.shape[1] != expected:
        raise ValueError(f"packed tile has {flat.shape[1]} uint16, expected {expected} for tier {bits}")
    ends = ring_ends(bits)
    ring = int(ends[-1])
    positions = (ends[:, None] - 16 + np.arange(16)[None, :]) % ring
    weights = (1 << np.arange(15, -1, -1)).astype(np.uint32)
    out = np.empty((flat.shape[0], 256), dtype=np.uint16)
    for start in range(0, flat.shape[0], chunk):
        ring_bits = _ring_bits(flat[start:start + chunk])
        out[start:start + chunk] = (
            ring_bits[:, positions].astype(np.uint32) * weights
        ).sum(axis=-1)
    return out.reshape(packed.shape[:-1] + (256,))


def pack(words, bits: int) -> np.ndarray:
    """(..., 256) windows -> (..., 16*K) uint16 packed tiles."""
    bits = _validate_bits(bits)
    words = np.asarray(words).astype(np.int64) & 0xFFFF
    lead = words.shape[:-1]
    words = words.reshape(-1, 256)
    tiles = words.shape[0]
    widths = step_widths(bits)
    ends = np.cumsum(widths)
    ring = int(ends[-1])
    stream = np.zeros((tiles, ring), dtype=np.uint8)
    for i in range(256):
        width = int(widths[i])
        for b in range(width):
            stream[:, ends[i] - width + b] = (words[:, i] >> (width - 1 - b)) & 1
    be = np.packbits(stream, axis=1).reshape(tiles, ring // 32, 4)
    u32 = be.copy().view(">u4").reshape(tiles, ring // 32).astype(np.uint32)
    out = np.empty((tiles, ring // 16), dtype=np.uint16)
    out[:, 0::2] = u32 & 0xFFFF
    out[:, 1::2] = u32 >> 16
    return out.reshape(lead + (ring // 16,))


def decode_inner(trellis, bits: int | None = None, codebook: str = "mul1") -> np.ndarray:
    """[tk, tn, 16*K] I16 packed trellis -> [tk*16, tn*16] float64 W_hat.

    ``bits`` defaults to K2.5 for a 40-uint16 tile and K = last_dim/16 otherwise.
    Values are the exact fp16 codebook outputs widened to float64, in row-major
    weight order; no Hadamard rotations or suh/svh scales are applied.
    """
    array = np.asarray(trellis)
    if array.ndim != 3:
        raise ValueError(f"trellis requires rank 3 [k/16, n/16, words], got {array.shape}")
    if bits is None:
        bits = K25 if array.shape[-1] == 40 else None
        if bits is None:
            if array.shape[-1] % 16:
                raise ValueError(f"trellis last dim {array.shape[-1]} is not 16 x bits or 40")
            bits = array.shape[-1] // 16
    bits = _validate_bits(bits)
    if array.shape[-1] != tile_u16(bits):
        raise ValueError(f"trellis last dim {array.shape[-1]} does not match tier {bits}")
    tk, tn, _ = array.shape
    windows = unpack(array.reshape(tk * tn, -1), bits)
    values = decode(windows, codebook)  # ring order, (T, 256)
    tiles = np.empty_like(values)
    tiles[:, tile_perm()] = values
    return tiles.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16).astype(np.float64)


decode_tiles = decode_inner


def hadamard128(values, axis=-1) -> np.ndarray:
    x = np.moveaxis(np.asarray(values, dtype=np.float64), axis, -1)
    if x.shape[-1] % 128:
        raise ValueError("Hadamard dimension must be a multiple of 128")
    shape = x.shape
    blocks = x.copy().reshape(-1, 128)
    step = 1
    while step < 128:
        view = blocks.reshape(-1, 128 // (2 * step), 2, step)
        left, right = view[:, :, 0].copy(), view[:, :, 1].copy()
        view[:, :, 0], view[:, :, 1] = left + right, left - right
        step *= 2
    return np.moveaxis((blocks / np.sqrt(128.0)).reshape(shape), -1, axis)


def dequantize(trellis, suh, svh, bits: int | None = None, codebook: str = "mul1") -> np.ndarray:
    """Materialize the EXL3 weight W = diag(suh) H W_hat H diag(svh) in float64."""
    inner = decode_inner(trellis, bits, codebook)
    if inner.shape != (len(suh), len(svh)):
        raise ValueError("trellis and rotation geometry disagree")
    weight = hadamard128(inner.T).T * np.asarray(suh, dtype=np.float64)[:, None]
    return hadamard128(weight) * np.asarray(svh, dtype=np.float64)[None, :]


def is_tail_biting(windows, bits: int) -> bool:
    """Every window's top 16-D(i) bits equal the previous window's low bits."""
    bits = _validate_bits(bits)
    words = np.asarray(windows).astype(np.int64).reshape(-1, 256) & 0xFFFF
    widths = step_widths(bits)
    previous = np.roll(words, 1, axis=1)
    return bool(np.all((words >> widths) == (previous & ((1 << (16 - widths)) - 1))))


def self_test(seed: int = 2505) -> bool:
    """Deterministic geometry, bitstream, decode and permutation checks."""
    rng = np.random.default_rng(seed)
    widths = step_widths(K25)
    assert widths.shape == (256,) and int(widths.sum()) == 640
    ends = ring_ends(K25)
    assert int(ends[-1]) == 640 and int(ends[0]) == 2 and int(ends[1]) == 5
    assert len(set(tile_perm().tolist())) == 256

    # Scalar bitstream reference for one K2.5 tile: pack known windows, unpack
    # them bit by bit, and compare against the 16-bit ring windows.
    words = rng.integers(0, 1 << 16, size=(3, 256), dtype=np.uint16)
    packed = pack(words, K25)
    assert packed.shape == (3, 40)
    unpacked = unpack(packed, K25)
    assert is_tail_biting(unpacked, K25)
    widths = step_widths(K25)
    ends = np.cumsum(widths)
    ring = int(ends[-1])
    for tile in range(3):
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
            assert value == int(unpacked[tile, i])

    # Mul1 codebook exactness against the reference FMA expression, and decode
    # through decode_inner for a [tk, tn, 40] tile.
    idx = rng.integers(0, 1 << 16, size=17, dtype=np.uint16)
    got = decode(idx, "mul1")
    assert got.dtype == np.float16
    x = (idx.astype(np.uint64) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = sum((x >> np.uint64(s)) & np.uint64(0xFF) for s in (0, 8, 16, 24)).astype(np.float64)
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    expected = ((1024.0 + bsum) * k_inv + k_bias).astype(np.float16)
    assert np.array_equal(got, expected)
    packed_tiles = rng.integers(0, 1 << 16, size=(2, 3, 40), dtype=np.uint16).view(np.int16)
    inner = decode_inner(packed_tiles)
    assert inner.shape == (32, 48)
    assert np.all(np.isfinite(inner))
    return True


if __name__ == "__main__":
    self_test()
    print("exl3_frac self-test passed")
