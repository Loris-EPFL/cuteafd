"""Shared EXL3 decoder tier codes and K2.5 (half-integer) geometry.

Mirrors the pure-geometry helpers in
``third_party/sparkinfer/b12x/moe/_shared/kernels/trellis_ring.py`` without
importing CuTe/CUDA. Every ``bits`` value that names an integer K (1..6) also
accepts ``K25 = 25`` for K = 2.5, which is legal with the MUL1 codebook only.
Tier lists sort by real width, so ``[25, 3]`` (2.5 < 3) is ascending; the
package tag renders 25 as ``2h`` and ``[25, 3]`` as ``k2h3``.
"""

from __future__ import annotations

import os

K25 = 25
INTEGER_TIERS = frozenset(range(1, 7))
ALLOWED_TIERS = INTEGER_TIERS | {K25}
K25_PREFILL_ENV = "CUTEAFD_V41_K25_PREFILL"


def resolve_prefill_warp_specialized(bits, warp_specialized: bool, *, env=None) -> bool:
    """Mirror SparkInfer's resolve_k25_prefill_warp_specialized.

    Integer-only tier families are unchanged. Any tier 25 resolves to the
    cooperative prefill arm unless CUTEAFD_V41_K25_PREFILL=ws.
    """
    tiers = tuple(int(value) for value in bits)
    if not any(is_half(value) for value in tiers):
        return bool(warp_specialized)
    source = os.environ if env is None else env
    mode = str(source.get(K25_PREFILL_ENV, "coop")).strip().lower() or "coop"
    if mode not in ("coop", "ws"):
        raise ValueError(f"{K25_PREFILL_ENV} must be 'coop' or 'ws', got {mode!r}")
    if mode == "coop":
        return False
    return bool(warp_specialized)


def is_half(bits: int) -> bool:
    return not isinstance(bits, bool) and bits == K25


def k2(bits: int) -> int:
    """Doubled bits per weight: 2 * K, and 5 for the K2.5 tier."""
    bits = _checked(bits)
    return 5 if bits == K25 else 2 * bits


def actual_bits(bits: int) -> float:
    return k2(bits) / 2.0


def tile_u16(bits: int) -> int:
    """uint16 elements of one 256-weight tile (the trellis last dimension)."""
    return 8 * k2(bits)


def tile_u32(bits: int) -> int:
    """uint32 words of one 256-weight ring."""
    return 4 * k2(bits)


def tile_bytes(bits: int) -> int:
    """Bytes of one 16x16 tile (32 * K for integer K, 80 for K2.5)."""
    return 16 * k2(bits)


def _checked(bits: int) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in ALLOWED_TIERS:
        raise ValueError(f"unsupported EXL3 tier {bits!r} (expected integer K1..K6 or 25)")
    return bits


def validate_tier(bits: int, allowed, *, codebook: str | None = None) -> int:
    """Validate one tier code against ``allowed`` and the MUL1-only K2.5 rule."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in allowed:
        raise ValueError(
            f"unsupported EXL3 tier {bits!r}; expected one of {sorted(allowed)}"
        )
    if bits == K25 and codebook is not None and codebook != "mul1":
        raise ValueError(
            f"EXL3 K2.5 tier {K25} requires the mul1 codebook, got {codebook!r}"
        )
    return bits


def tier_sort_key(bits: int) -> int:
    return k2(bits)


def validate_tiers(bits, allowed, *, codebook: str | None = None) -> tuple[int, ...]:
    tiers = tuple(bits)
    for tier in tiers:
        validate_tier(tier, allowed, codebook=codebook)
    if len(set(tiers)) != len(tiers):
        raise ValueError(f"EXL3 decoder tiers must be distinct: {list(tiers)}")
    if K25 in tiers and list(tiers) != sorted(tiers, key=tier_sort_key):
        raise ValueError(
            f"EXL3 decoder tiers must be ascending by real bits (K2.5 before integer tiers): {list(tiers)}"
        )
    return tiers


def tier_tag(bits: int) -> str:
    bits = _checked(bits)
    return "2h" if bits == K25 else str(bits)


def tier_tag_for(bits) -> str:
    return "".join(tier_tag(tier) for tier in bits)


def parse_tier_tag(tag: str) -> tuple[int, ...]:
    """Parse a package tier tag such as ``23``, ``2h3`` or ``46``."""
    if not isinstance(tag, str) or not tag:
        raise ValueError(f"invalid EXL3 tier tag {tag!r}")
    tiers = []
    index = 0
    while index < len(tag):
        if tag.startswith("2h", index):
            tiers.append(K25)
            index += 2
        elif tag[index].isdigit():
            value = int(tag[index])
            if value not in INTEGER_TIERS:
                raise ValueError(f"invalid EXL3 tier {tag[index]!r} in {tag!r}")
            tiers.append(value)
            index += 1
        else:
            raise ValueError(f"invalid EXL3 tier tag {tag!r}")
    return tuple(tiers)


def tier_from_trellis_last_dim(last_dim: int, *, mul1: bool) -> int:
    """Derive a tier from a trellis tensor's last dimension.

    A 40-uint16 tile is K2.5 and is only legal beside a ``.mul1`` marker.
    """
    if isinstance(last_dim, bool) or not isinstance(last_dim, int) or last_dim <= 0:
        raise ValueError(f"invalid EXL3 trellis last dimension {last_dim!r}")
    if last_dim == tile_u16(K25):
        if not mul1:
            raise ValueError("EXL3 trellis last dim 40 is K2.5 and requires a .mul1 marker")
        return K25
    if last_dim % 16:
        raise ValueError(f"EXL3 trellis last dim {last_dim} is not 16 x bits")
    bits = last_dim // 16
    if bits not in INTEGER_TIERS:
        raise ValueError(f"EXL3 trellis last dim {last_dim} names unsupported tier K{bits}")
    return bits


def bits_per_weight_for_tier(bits: int) -> int:
    """Manifest/storage ``bits_per_weight`` value for a tier code."""
    return _checked(bits)


def tier_from_bits_per_weight(value) -> int:
    """Parse a storage-map ``bits_per_weight`` (integer tier, 25, or legacy 2.5)."""
    if isinstance(value, bool):
        raise ValueError(f"invalid EXL3 bits_per_weight {value!r}")
    if isinstance(value, int) and value in ALLOWED_TIERS:
        return value
    if isinstance(value, float) and value == 2.5:
        return K25
    raise ValueError(f"invalid EXL3 bits_per_weight {value!r}")
