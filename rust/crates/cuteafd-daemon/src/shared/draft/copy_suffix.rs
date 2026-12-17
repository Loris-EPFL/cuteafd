//! Incremental suffix index for internal context copy.
//!
//! The index stores the request's prompt + generated token history and maps
//! exact suffix n-grams (`k = 3, 4, 8`) to their newest candidate end
//! positions. Appending one token inserts the n-grams ending at the previous
//! history length, so appends are O(1) expected time (bounded candidate rings
//! and amortised bounded trimming), with no backward scan per extension.
//!
//! A candidate end `e` is the position after a previous occurrence of the
//! suffix's last `k` tokens; a proposal copies `tokens[e..]` after verifying a
//! backward match of at least `min_match` tokens. This matches the semantics
//! of `cuteafd_core::prediction` without depending on its client-prediction
//! sentinel state.

use std::collections::HashMap;

pub(crate) const MAX_CANDIDATES: usize = 64;
pub(crate) const MAX_BACKWARD: usize = 64;
pub(crate) const DEFAULT_MAX_INDEXED_TOKENS: usize = 262_144;
/// Tokens at or above this id are virtual/sentinel values and never drafted.
pub(crate) const VIRTUAL_BASE: u32 = 1 << 24;

pub(crate) fn ngram_width(min_match: usize) -> Option<usize> {
    match min_match {
        0 => None,
        1..=3 => Some(3),
        4 => Some(4),
        _ => Some(8),
    }
}

fn push_candidate(list: &mut Vec<u32>, end: usize) {
    if list.len() == MAX_CANDIDATES {
        list.remove(0);
    }
    list.push(end as u32);
}

/// Exact suffix n-gram index over a bounded token history.
#[derive(Clone, Debug)]
pub(crate) struct SuffixCopyIndex<M> {
    tokens: Vec<u32>,
    metas: Vec<M>,
    k3: HashMap<[u32; 3], Vec<u32>>,
    k4: HashMap<[u32; 4], Vec<u32>>,
    k8: HashMap<[u32; 8], Vec<u32>>,
    /// `0` means unlimited (tests); production uses the bounded default.
    max_tokens: usize,
}

impl<M: Copy> Default for SuffixCopyIndex<M> {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_INDEXED_TOKENS)
    }
}

impl<M: Copy> SuffixCopyIndex<M> {
    pub(crate) fn new(max_tokens: usize) -> Self {
        Self {
            tokens: Vec::new(),
            metas: Vec::new(),
            k3: HashMap::new(),
            k4: HashMap::new(),
            k8: HashMap::new(),
            max_tokens,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.tokens.clear();
        self.metas.clear();
        self.k3.clear();
        self.k4.clear();
        self.k8.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub(crate) fn token(&self, index: usize) -> Option<u32> {
        self.tokens.get(index).copied()
    }

    pub(crate) fn meta(&self, index: usize) -> Option<&M> {
        self.metas.get(index)
    }

    fn insert_end(&mut self, end: usize) {
        if end >= 3 {
            let key = [self.tokens[end - 3], self.tokens[end - 2], self.tokens[end - 1]];
            push_candidate(self.k3.entry(key).or_default(), end);
        }
        if end >= 4 {
            let key = [self.tokens[end - 4], self.tokens[end - 3], self.tokens[end - 2], self.tokens[end - 1]];
            push_candidate(self.k4.entry(key).or_default(), end);
        }
        if end >= 8 {
            let mut key = [0u32; 8];
            key.copy_from_slice(&self.tokens[end - 8..end]);
            push_candidate(self.k8.entry(key).or_default(), end);
        }
    }

    fn rebuild(&mut self) {
        self.k3.clear();
        self.k4.clear();
        self.k8.clear();
        let len = self.tokens.len();
        for end in 3..len {
            let key = [self.tokens[end - 3], self.tokens[end - 2], self.tokens[end - 1]];
            push_candidate(self.k3.entry(key).or_default(), end);
        }
        for end in 4..len {
            let key = [self.tokens[end - 4], self.tokens[end - 3], self.tokens[end - 2], self.tokens[end - 1]];
            push_candidate(self.k4.entry(key).or_default(), end);
        }
        for end in 8..len {
            let mut key = [0u32; 8];
            key.copy_from_slice(&self.tokens[end - 8..end]);
            push_candidate(self.k8.entry(key).or_default(), end);
        }
    }

    fn trim(&mut self) {
        if self.max_tokens == 0 || self.tokens.len() < self.max_tokens {
            return;
        }
        let chunk = (self.max_tokens / 4).max(1);
        let drop = (self.tokens.len() - self.max_tokens + 1).max(chunk).min(self.tokens.len());
        self.tokens.drain(..drop);
        self.metas.drain(..drop);
        self.rebuild();
    }

    /// Append one token and its metadata. The n-gram ending at the previous
    /// history length joins the index before the new token is stored, so the
    /// current suffix itself is never returned as its own candidate.
    pub(crate) fn append(&mut self, token: u32, meta: M) {
        self.trim();
        let end = self.tokens.len();
        self.insert_end(end);
        self.tokens.push(token);
        self.metas.push(meta);
    }

    /// Longest backward match against an earlier suffix occurrence, newest
    /// candidate winning ties. Returns `(match_len, candidate_start)` where
    /// `candidate_start` is the position of the token after the matched prior
    /// n-gram (the first token to copy).
    pub(crate) fn suffix_match(&self, min_match: usize) -> Option<(usize, usize)> {
        let k = ngram_width(min_match)?;
        if min_match > MAX_BACKWARD || self.tokens.len() < k {
            return None;
        }
        let len = self.tokens.len();
        if self.tokens[len - k..].iter().any(|&token| token >= VIRTUAL_BASE) {
            return None;
        }
        let ends: &[u32] = match k {
            3 => {
                let key = [self.tokens[len - 3], self.tokens[len - 2], self.tokens[len - 1]];
                self.k3.get(&key).map_or(&[], Vec::as_slice)
            }
            4 => {
                let key = [self.tokens[len - 4], self.tokens[len - 3], self.tokens[len - 2], self.tokens[len - 1]];
                self.k4.get(&key).map_or(&[], Vec::as_slice)
            }
            _ => {
                let mut key = [0u32; 8];
                key.copy_from_slice(&self.tokens[len - 8..len]);
                self.k8.get(&key).map_or(&[], Vec::as_slice)
            }
        };
        let mut best = 0usize;
        let mut best_start = None;
        for &end in ends.iter().rev() {
            let e = end as usize;
            if e >= len {
                continue;
            }
            let limit = MAX_BACKWARD.min(e).min(len);
            let mut matched = 0usize;
            while matched < limit
                && self.tokens[len - 1 - matched] == self.tokens[e - 1 - matched]
            {
                matched += 1;
            }
            if matched > best {
                best = matched;
                best_start = Some(e);
                if best >= MAX_BACKWARD {
                    break;
                }
            }
        }
        if best >= min_match {
            best_start.map(|start| (best, start))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn brute(history: &[u32], min_match: usize) -> Option<(usize, usize)> {
        let k = ngram_width(min_match)?;
        if min_match > MAX_BACKWARD || history.len() < k {
            return None;
        }
        let len = history.len();
        if history[len - k..].iter().any(|&token| token >= VIRTUAL_BASE) {
            return None;
        }
        let key = &history[len - k..];
        let mut seen = 0usize;
        let mut best = 0usize;
        let mut best_start = None;
        for e in (k..len).rev() {
            if &history[e - k..e] != key {
                continue;
            }
            seen += 1;
            if seen > MAX_CANDIDATES {
                break;
            }
            let limit = MAX_BACKWARD.min(e).min(len);
            let mut matched = 0usize;
            while matched < limit && history[len - 1 - matched] == history[e - 1 - matched] {
                matched += 1;
            }
            if matched > best {
                best = matched;
                best_start = Some(e);
                if best >= MAX_BACKWARD {
                    break;
                }
            }
        }
        if best >= min_match { best_start.map(|start| (best, start)) } else { None }
    }

    #[test]
    fn randomized_matches_brute_force_longest_suffix() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for _ in 0..80 {
            let len = 1 + (next() % 180) as usize;
            let vocabulary = 1 + next() % 5;
            let mut history = Vec::with_capacity(len);
            let mut index = SuffixCopyIndex::<()>::new(0);
            for _ in 0..len {
                let token = next() % vocabulary;
                history.push(token);
                index.append(token, ());
                for min_match in [3, 4, 8, 12] {
                    assert_eq!(index.suffix_match(min_match), brute(&history, min_match),
                        "history={history:?} min={min_match}");
                }
            }
        }
    }

    #[test]
    fn candidate_rings_are_bounded_and_trimming_is_amortized() {
        let mut index = SuffixCopyIndex::<()>::new(4096);
        let started = Instant::now();
        for i in 0..24_000u32 {
            index.append(i % 19, ());
            index.suffix_match(4);
        }
        assert!(index.len() <= 4096);
        assert!(index.k3.values().all(|ends| ends.len() <= MAX_CANDIDATES));
        assert!(index.k4.values().all(|ends| ends.len() <= MAX_CANDIDATES));
        assert!(index.k8.values().all(|ends| ends.len() <= MAX_CANDIDATES));
        assert!(started.elapsed() < Duration::from_secs(10),
            "incremental append/query took {:?}", started.elapsed());
    }

    #[test]
    fn virtual_tokens_never_match_and_append_uses_previous_length() {
        let mut index = SuffixCopyIndex::<()>::new(0);
        for token in [1, 2, 3, 1, 2, 3] {
            index.append(token, ());
        }
        // The suffix [1,2,3] must find its earlier occurrence ending at 3.
        assert_eq!(index.suffix_match(3), Some((3, 3)));
        index.append(4, ());
        assert_eq!(index.suffix_match(3), None);
        index.append(VIRTUAL_BASE + 1, ());
        assert_eq!(index.suffix_match(3), None);

    }
}
