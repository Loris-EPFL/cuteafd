//! OpenAI `prediction` launch settings and tokenizer-side conversion.
//!
//! The predicted content parts are tokenized independently (no BOS), joined
//! with the prediction sentinel between non-empty parts, and capped at
//! `PREDICTION_MAX` tokens including those sentinels. The tokens never enter
//! the prompt, KV cache or penalties; they only seed the draft policy's
//! external suffix index.
use cuteafd_core::prediction::SENTINEL;

/// `PREDICTION` / `PREDICTION_MAX` (V4.1; default on, 65536, max 262144).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Settings {
    pub enabled: bool,
    pub max_tokens: usize,
}

impl Settings {
    pub(crate) const MAX: usize = 262_144;

    pub(crate) fn from_args(args: &crate::cli::NativeServeArgs) -> Self {
        let speculating = args.dspark
            && !matches!(args.draft_length.control(), cuteafd_core::DraftControl::Off);
        Self {
            enabled: args.prediction == "on" && speculating,
            max_tokens: (args.prediction_max as usize).min(Self::MAX),
        }
    }
}

/// Tokenize prediction content parts (Mia's `chat.prepare` rule): skip empty
/// or unencodable parts, join with the sentinel, and truncate the final part
/// at `cap` tokens (sentinel included).
pub(crate) fn tokenize_parts(
    parts: &[String],
    cap: usize,
    mut encode: impl FnMut(&str) -> Option<Vec<u32>>,
) -> Vec<u32> {
    if cap == 0 { return Vec::new(); }
    let mut ids = Vec::new();
    for part in parts {
        if part.is_empty() || ids.len() >= cap { continue; }
        let Some(encoded) = encode(part) else { continue; };
        if encoded.is_empty() { continue; }
        if !ids.is_empty() {
            if ids.len() + 1 >= cap { break; }
            ids.push(SENTINEL);
        }
        let take = encoded.len().min(cap - ids.len());
        ids.extend_from_slice(&encoded[..take]);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_word(part: &str) -> Option<Vec<u32>> {
        if part == "bad" { return None; }
        Some(part.bytes().map(|b| 100 + b as u32).collect())
    }

    #[test]
    fn parts_join_with_sentinels_and_cap_truncates_the_last_part() {
        assert_eq!(tokenize_parts(&[], 16, encode_word), Vec::<u32>::new());
        let parts = vec!["ab".to_string(), String::new(), "bad".to_string(), "cd".to_string()];
        assert_eq!(tokenize_parts(&parts, 16, encode_word), vec![197, 198, SENTINEL, 199, 200]);
        // cap includes sentinels; a second part only starts if sentinel + token fit.
        assert_eq!(tokenize_parts(&parts, 4, encode_word), vec![197, 198, SENTINEL, 199]);
        assert_eq!(tokenize_parts(&parts, 3, encode_word), vec![197, 198]);
        assert_eq!(tokenize_parts(&parts, 2, encode_word), vec![197, 198]);
        assert_eq!(tokenize_parts(&parts, 1, encode_word), vec![197]);
        assert!(tokenize_parts(&parts, 0, encode_word).is_empty());
    }
}
