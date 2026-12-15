//! EXL3 tier codes. Integer K is its own code (2..=6); the half-integer K2.5
//! uses the distinguished code [`K25`] so tier values stay integers and never
//! pass through floating point truncation.
//!
//! A 256-weight trellis tile is a ring of `k2(bits)` doubled bits per weight:
//! `tile_u16(bits) = 8 * k2(bits)` uint16 words (16 K for integer K, 40 for
//! K2.5) and `tile_bytes(bits) = 16 * k2(bits)` bytes (32 K, or 80).

/// Tier code for the half-integer EXL3 K2.5 rate (MUL1 codebook only).
pub const K25: usize = 25;

/// Whether `bits` is the K2.5 tier code.
pub fn is_half(bits: usize) -> bool {
    bits == K25
}

/// Doubled bits per weight: `2 * K`, and 5 for K2.5.
pub fn k2(bits: usize) -> usize {
    if is_half(bits) { 5 } else { 2 * bits }
}

/// uint16 words of one 256-weight trellis ring (16 K for integer K, 40 for K2.5).
pub fn tile_u16(bits: usize) -> usize {
    8 * k2(bits)
}

/// Bytes of one 16x16 trellis tile (32 K for integer K, 80 for K2.5).
pub fn tile_bytes(bits: usize) -> usize {
    16 * k2(bits)
}

/// Whether `bits` names a supported expert decoder tier (K2..K6 or K2.5).
pub fn is_tier(bits: usize) -> bool {
    (2..=6).contains(&bits) || is_half(bits)
}

/// Package-name rendering of one tier: `2h` for K2.5, the decimal integer otherwise.
pub fn tier_tag(bits: usize) -> String {
    if is_half(bits) { "2h".to_owned() } else { bits.to_string() }
}

/// Concatenated package-name tier digits in ascending real-bit order.
pub fn tier_digits(tiers: &[usize]) -> String {
    tiers.iter().map(|&bits| tier_tag(bits)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_tiers_keep_the_byte_identical_geometry() {
        for (bits, words, bytes) in [(2, 32, 64), (3, 48, 96), (4, 64, 128), (5, 80, 160), (6, 96, 192)] {
            assert!(!is_half(bits));
            assert_eq!(k2(bits), 2 * bits);
            assert_eq!(tile_u16(bits), words);
            assert_eq!(tile_u16(bits), 16 * bits);
            assert_eq!(tile_bytes(bits), 32 * bits);
            assert_eq!(tile_u16(bits) * 2, tile_bytes(bits));
            assert_eq!(tier_digits(&[bits]), bits.to_string());
        }
    }

    #[test]
    fn k25_is_a_half_tier_with_eighty_byte_tiles() {
        assert_eq!(K25, 25);
        assert!(is_half(K25));
        assert!(is_tier(K25));
        assert_eq!(k2(K25), 5);
        assert_eq!(tile_u16(K25), 40);
        assert_eq!(tile_bytes(K25), 80);
        assert_eq!(tile_u16(K25) / 2, 20, "20 uint32 words");
        assert_eq!(tier_tag(K25), "2h");
        assert_eq!(tier_digits(&[K25, 3]), "2h3");
        assert_eq!(tier_digits(&[2, 3]), "23");
        assert!(!is_tier(7));
        assert!(!is_tier(24));
    }
}
