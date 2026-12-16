//! Grammar-forced draft rows ("jump-forward") for V4.1 constrained decoding.
//!
//! When the active request grammar admits exactly one non-stop token, the
//! token is already known before the target forward runs. A forced run is a
//! contiguous sequence of such tokens placed as leading verify rows right
//! after the anchor. Every forced row has certain acceptance under the grammar
//! mask, so greedy and sampled verification emit the same token as a serial
//! decode round; the round still runs the target forward for KV state.
//!
//! When every lane member has a forced run, the dSpark proposal pass adds no
//! usable rows and is skipped. Forced rows take precedence over prediction and
//! history rows in the row-budget fit, are never rejected by the draft policy's
//! yield pricing, and are charged their real rows in the online round-cost
//! model (`Policy::observe_timed` receives every outcome's row count).

use std::sync::atomic::{AtomicU64, Ordering};

/// Default maximum forced tokens placed in one verification round.
pub(crate) const DEFAULT_MAX: usize = 16;
/// Largest launcher/CLI value; the runtime still caps by the per-request verify
/// row budget and the remaining output budget.
pub(crate) const MAX: usize = 64;

static FORCED_ROWS: AtomicU64 = AtomicU64::new(0);
static FORCED_RUNS: AtomicU64 = AtomicU64::new(0);
static ROUNDS_SKIPPING_DRAFT: AtomicU64 = AtomicU64::new(0);

/// `JUMP_FORWARD` and `FORCED_RUN_MAX` (V4.1; default on, 16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub enabled: bool,
    pub max: usize,
    /// Per-lane decode/verify row budget (`DECODE_ROWS`), needed for the
    /// no-drafter path's forced-row fit and its KV reservation step.
    pub lane_rows: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { enabled: true, max: DEFAULT_MAX, lane_rows: cuteafd_core::V41_VERIFY_ROWS }
    }
}

impl Settings {
    pub(crate) fn from_args(args: &crate::cli::NativeServeArgs) -> Self {
        Self {
            enabled: args.jump_forward == "on",
            max: (args.forced_run_max as usize).min(MAX),
            lane_rows: args.resolved_decode_rows() as usize,
        }
    }
}

/// Fair-share the verify-row budget across wanted forced prefixes. Forced rows
/// are never rejected by pricing: they are allocated first, round-robin one
/// token at a time in request order, and only the physical row budget caps
/// them.
pub(crate) fn allocate(wanted: &[usize], budget: usize) -> Vec<usize> {
    let mut granted = vec![0usize; wanted.len()];
    let mut left = budget;
    while left > 0 {
        let mut progressed = false;
        for (slot, count) in granted.iter_mut().zip(wanted) {
            if left == 0 { break; }
            if *slot < *count {
                *slot += 1;
                left -= 1;
                progressed = true;
            }
        }
        if !progressed { break; }
    }
    granted
}

/// Record forced verify rows and contiguous forced runs placed in a round.
pub(crate) fn record(rows: usize, runs: usize) {
    if rows > 0 { FORCED_ROWS.fetch_add(rows as u64, Ordering::Relaxed); }
    if runs > 0 { FORCED_RUNS.fetch_add(runs as u64, Ordering::Relaxed); }
}

/// Record a lane round whose dSpark draft pass was skipped because every
/// member's proposal was fully forced.
pub(crate) fn record_skip() {
    ROUNDS_SKIPPING_DRAFT.fetch_add(1, Ordering::Relaxed);
}

/// Lifetime `(forced_rows, forced_runs, rounds_skipping_draft)` for `/v1/stats`.
pub(crate) fn counters() -> (u64, u64, u64) {
    (FORCED_ROWS.load(Ordering::Relaxed), FORCED_RUNS.load(Ordering::Relaxed),
        ROUNDS_SKIPPING_DRAFT.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_gives_forced_rows_first_and_fairly_caps_the_lane_budget() {
        assert_eq!(allocate(&[3, 2], 10), vec![3, 2]);
        assert_eq!(allocate(&[3, 2], 4), vec![2, 2]);
        assert_eq!(allocate(&[3, 2], 3), vec![2, 1]);
        assert_eq!(allocate(&[4, 4], 0), vec![0, 0]);
        assert_eq!(allocate(&[], 8), Vec::<usize>::new());
    }
}
