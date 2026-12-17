//! History copies continue a neural draft the request's own history agrees with.
//!
//! The copy window is the continuation of the latest earlier occurrence of the
//! request's last 4-8 tokens. It extends a draft only when every drafted
//! position the policy kept matches it; the copied positions are then verified
//! on their own acceptance history (`cuteafd_core::DraftHistory`'s copy track).

#[path = "copy_suffix.rs"]
mod copy_suffix;
#[path = "copy_state.rs"]
pub(crate) mod copy_state;
pub(crate) use copy_state::{
    CopyProposal, CopyState, CopyStateMachine, CopySuffixConfig, CopyTokenMeta, SuffixCopyState,
    COPY_MAX_DEFAULT, COPY_MAX_LIMIT,
};

/// Most copy positions beyond the neural draft.
pub(crate) const COPY_EXTENSION: usize = 32;
pub(crate) const MIN_DRAFT_AGREEMENT: usize = 3;
pub(crate) const MIN_ANCHORED_MATCH: usize = 7;

/// The copy tokens that follow `drafted`, when the window agrees with all of
/// it: at least three drafts and seven anchored tokens (suffix plus drafts).
pub(crate) fn continuation<'h>(history: &'h [u32], drafted: &[u32], greedy: bool) -> Option<&'h [u32]> {
    if !greedy || drafted.len() < MIN_DRAFT_AGREEMENT { return None; }
    let (_, suffix, copy) = window(history, drafted.len() + COPY_EXTENSION);
    if suffix + drafted.len() < MIN_ANCHORED_MATCH || copy.len() <= drafted.len()
        || drafted != &copy[..drafted.len()] { return None; }
    Some(&copy[drafted.len()..])
}

/// Trace-only agreement with the same selected history copy, independent of room.
pub(crate) fn agreement(history: &[u32], drafted: &[u32]) -> usize {
    let (_, _, copy) = window(history, drafted.len());
    copy.iter().zip(drafted).take_while(|(copied, neural)| copied == neural).count()
}

pub(crate) fn trace_window(history: &[u32], limit: usize) -> (Option<usize>, usize, Vec<u32>) {
    let (start, suffix, copy) = window(history, limit);
    (start, suffix, copy.to_vec())
}

/// Latest earlier occurrence of the longest matching history suffix (4-8 tokens).
///
/// One backward pass over the candidate ends: a candidate end `e` (the copy
/// starts at `e`) matches `n` tokens when the `n` tokens before it equal the
/// history's last `n`. The first end found for each length is its latest start, and
/// the longest length wins, exactly as searching 8, 7, ..., 4 in turn would pick,
/// but a history with no match is read once, not five times (2.5 ms against 0.1 ms
/// at 256K tokens, paid every greedy round). Most ends fail on the last token alone.
fn window(history: &[u32], limit: usize) -> (Option<usize>, usize, &[u32]) {
    let len = history.len();
    if len <= 4 { return (None, 0, &[]); }
    let last = history[len - 1];
    let mut start_of = [0usize; 9];
    let mut longest = 0usize;
    for e in (4..len).rev() {
        if history[e - 1] != last { continue; }
        let max = 8.min(e);
        let mut m = 1;
        while m < max && history[e - 1 - m] == history[len - 1 - m] { m += 1; }
        if m > longest && m >= 4 {
            for n in longest.max(3) + 1..=m { start_of[n] = e - n; }
            longest = m;
            if longest == 8 { break; }
        }
    }
    if longest < 4 { return (None, 0, &[]); }
    let from = start_of[longest] + longest;
    (Some(start_of[longest]), longest, &history[from..from + limit.min(len - from)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `copy` after an eight-token stretch that the history then repeats `suffix` tokens of.
    fn history(copy: &[u32], suffix: usize) -> Vec<u32> {
        let mut history: Vec<u32> = (1..=8).collect();
        history.extend_from_slice(copy);
        history.extend(900..910);
        history.extend((9 - suffix) as u32..=8);
        history
    }

    /// The straightforward search the single pass replaces: each length from 8 down
    /// to 4, scanning the whole history backward.
    fn window_reference(history: &[u32], limit: usize) -> (Option<usize>, usize, &[u32]) {
        let len = history.len();
        for n in (4..=8).rev() {
            if len <= n { continue; }
            let tail = &history[len - n..];
            if let Some(start) = (0..len - n).rev().find(|&i| &history[i..i + n] == tail) {
                let from = start + n;
                return (Some(start), n, &history[from..from + limit.min(len - from)]);
            }
        }
        (None, 0, &[])
    }

    #[test]
    fn the_single_pass_picks_the_same_window_as_the_per_length_search() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for _ in 0..20_000 {
            let len = (next() % 220) as usize;
            let vocabulary = 1 + next() % 7;
            let history: Vec<u32> = (0..len).map(|_| next() % vocabulary).collect();
            for limit in [0, 4, 40] {
                assert_eq!(window(&history, limit), window_reference(&history, limit), "{history:?}");
            }
        }
    }

    #[test]
    fn an_agreeing_draft_is_continued_by_the_rest_of_the_window() {
        let copy: Vec<u32> = (100..150).collect();
        let history = history(&copy, 8);
        for width in [3, 5, 7, 16] {
            let tail = continuation(&history, &copy[..width], true).unwrap();
            assert_eq!(tail, &copy[width..width + COPY_EXTENSION]);
        }
        assert_eq!(trace_window(&history, 4), (Some(0), 8, copy[..4].to_vec()));
        assert_eq!(agreement(&history, &[100, 101, 7, 103]), 2);
    }

    #[test]
    fn disagreement_short_drafts_weak_anchors_and_sampling_do_not_copy() {
        let copy: Vec<u32> = (100..150).collect();
        let anchored = history(&copy, 8);
        assert!(continuation(&anchored, &[100, 101, 7], true).is_none());
        assert!(continuation(&anchored, &copy[..2], true).is_none());
        assert!(continuation(&anchored, &copy[..5], false).is_none());
        // Four matched tokens need three drafts to reach seven anchored.
        let weak = history(&copy, 4);
        assert!(continuation(&weak, &copy[..3], true).is_some());
        assert!(continuation(&(0..40).collect::<Vec<u32>>(), &[1, 2, 3], true).is_none());
    }
}
