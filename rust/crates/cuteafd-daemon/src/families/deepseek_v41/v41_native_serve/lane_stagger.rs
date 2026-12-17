//! Pure per-decode-call layout model and stagger configuration.
//!
//! No GPU, environment (except [`StaggerConfig::from_env`]), or scheduler
//! state lives here. The model is the least-squares fit from the overlap
//! design (`[I]` outside the measured rows 2..8):
//!
//! ```text
//! C(r) = 207.3 + 14.0 r us   (5090 critical chain)
//! S(r) = 172.1 + 58.9 r us   (Spark expert compute)
//! W(r) =  74.2 +  2.7 r us   (wire / launch / reply residual)
//! T(r) = 453.8 + 75.7 r us   (single-wave fit; merge time)
//! T_lock = C(max r) + k_pair * (S(r0) + S(r1)) + W(max r), k_pair = 0.93
//! T_stagger = (S(r0) + W(r0)) + (S(r1) + W(r1))
//! ```
use anyhow::{bail, Result};

/// Calibrated per-wave timing model. All times are microseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WaveModel {
    pub wave_base_us: f64,
    pub wave_per_row_us: f64,
    pub chain_base_us: f64,
    pub chain_per_row_us: f64,
    pub spark_base_us: f64,
    pub spark_per_row_us: f64,
    pub wire_base_us: f64,
    pub wire_per_row_us: f64,
    /// Overlapped-pair Spark efficiency (`2.95 / (2 * 1.583) = 0.93`).
    pub pair_overlap: f64,
}

impl WaveModel {
    pub(crate) const DEFAULT: Self = Self {
        wave_base_us: 453.8,
        wave_per_row_us: 75.7,
        chain_base_us: 207.3,
        chain_per_row_us: 14.0,
        spark_base_us: 172.1,
        spark_per_row_us: 58.9,
        wire_base_us: 74.2,
        wire_per_row_us: 2.7,
        pair_overlap: 0.93,
    };

    pub(crate) fn chain_us(&self, rows: f64) -> f64 {
        self.chain_base_us + self.chain_per_row_us * rows
    }

    pub(crate) fn spark_us(&self, rows: f64) -> f64 {
        self.spark_base_us + self.spark_per_row_us * rows
    }

    pub(crate) fn wire_us(&self, rows: f64) -> f64 {
        self.wire_base_us + self.wire_per_row_us * rows
    }

    /// Single-lane wave time `T(r)` (the `453.8 + 75.7 r` fit).
    pub(crate) fn wave_us(&self, rows: f64) -> f64 {
        self.wave_base_us + self.wave_per_row_us * rows
    }

    /// One merged lane holding all rows.
    pub(crate) fn merge_us(&self, total_rows: f64) -> f64 {
        self.wave_us(total_rows)
    }

    /// Two lockstep lanes. Equal lanes reduce to `C(r) + 2 k S(r) + W(r)`.
    pub(crate) fn lockstep_us(&self, rows_per_lane: [f64; 2]) -> f64 {
        let slowest = rows_per_lane[0].max(rows_per_lane[1]);
        self.chain_us(slowest)
            + self.pair_overlap * (self.spark_us(rows_per_lane[0]) + self.spark_us(rows_per_lane[1]))
            + self.wire_us(slowest)
    }

    pub(crate) fn lockstep_equal_us(&self, lane_rows: f64) -> f64 {
        self.lockstep_us([lane_rows, lane_rows])
    }

    /// One lane's Spark + wire wave while the other lane is on the 5090.
    pub(crate) fn stagger_wave_us(&self, rows: f64) -> f64 {
        self.spark_us(rows) + self.wire_us(rows)
    }

    /// Two sequential anti-phase waves. Equal lanes reduce to `2 (S(r) + W(r))`.
    pub(crate) fn stagger_us(&self, rows_per_lane: [f64; 2]) -> f64 {
        self.stagger_wave_us(rows_per_lane[0]) + self.stagger_wave_us(rows_per_lane[1])
    }

    pub(crate) fn stagger_equal_us(&self, lane_rows: f64) -> f64 {
        self.stagger_us([lane_rows, lane_rows])
    }
}

/// Parsed `V41_LANE_STAGGER` settings plus the model coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StaggerConfig {
    pub enabled: bool,
    /// Diagnostic override (`V41_LANE_STAGGER=force`): always select the gated
    /// two-lane stagger layout when both lanes are populated, bypassing the
    /// model, minimum-active and row guards. Used to measure the mechanism.
    pub force: bool,
    /// Minimum active requests before stagger is considered (default 4; 2 for
    /// the C2 sensitivity A/B).
    pub min_active: usize,
    /// Stagger must beat lockstep by this fraction of `T_lock` (default 2%).
    pub stagger_margin: f64,
    /// Merged must beat the available two-lane layout by this fraction (2%).
    pub merged_margin: f64,
    /// Sticky-plan band: retain the previous plan when it is within this
    /// fraction of the new target's predicted time (default 1%).
    pub hysteresis: f64,
    /// Model validation lower bound for lane rows (`R^2` measured for 2..8).
    pub min_stagger_rows: f64,
    /// Upper guard: above the measured 20-row solo anchor, duplicate expert
    /// reads and lost pair overlap make the linear anti-phase gain unreliable.
    pub max_stagger_rows: f64,
    pub model: WaveModel,
}

impl Default for StaggerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            force: false,
            min_active: 4,
            stagger_margin: 0.02,
            merged_margin: 0.02,
            hysteresis: 0.01,
            min_stagger_rows: 2.0,
            max_stagger_rows: 20.0,
            model: WaveModel::DEFAULT,
        }
    }
}

impl StaggerConfig {
    /// Parse the key values passed by WP3 (unset/empty means off/default).
    pub(crate) fn parse(stagger: Option<&str>, min_active: Option<&str>) -> Result<Self> {
        let (enabled, force) = parse_mode(stagger)?;
        let min_active = match min_active.map(str::trim).filter(|value| !value.is_empty()) {
            None => 4,
            Some(raw) => {
                let value: usize = raw.parse().map_err(|_| {
                    anyhow::anyhow!(
                        "V41_LANE_STAGGER_MIN_ACTIVE must be an integer 1..=4096 (got {raw:?})"
                    )
                })?;
                if !(1..=4096).contains(&value) {
                    bail!("V41_LANE_STAGGER_MIN_ACTIVE must be 1..=4096 (got {value})");
                }
                value
            }
        };
        Ok(Self { enabled, force, min_active, ..Self::default() })
    }

    pub(crate) fn from_env() -> Result<Self> {
        let stagger = std::env::var("V41_LANE_STAGGER").ok();
        let min_active = std::env::var("V41_LANE_STAGGER_MIN_ACTIVE").ok();
        Self::parse(stagger.as_deref(), min_active.as_deref())
    }
}

fn parse_mode(value: Option<&str>) -> Result<(bool, bool)> {
    let Some(raw) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok((false, false));
    };
    if raw.eq_ignore_ascii_case("force") {
        return Ok((true, true));
    }
    if raw == "1" || raw.eq_ignore_ascii_case("on") || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
    {
        return Ok((true, false));
    }
    if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
    {
        return Ok((false, false));
    }
    bail!("V41_LANE_STAGGER must be on|off|force (or true|false, 1|0); got {raw:?}")
}

/// The layout chosen for one decode call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayoutPlan {
    /// Only one lane has runnable members: unchanged existing single-lane path.
    Single,
    /// All active requests merged onto lane 0 (requires capacity and row budget).
    Merged,
    /// Two balanced lanes. `stagger: true` is the gated Stagger layout;
    /// `stagger: false` is the existing ungated lockstep fallback.
    Lanes { stagger: bool },
}

impl LayoutPlan {
    pub(crate) fn is_single(self) -> bool {
        matches!(self, Self::Single)
    }

    pub(crate) fn is_merged(self) -> bool {
        matches!(self, Self::Merged)
    }

    pub(crate) fn stagger_enabled(self) -> bool {
        matches!(self, Self::Lanes { stagger: true })
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Merged => "merged",
            Self::Lanes { stagger: true } => "stagger",
            Self::Lanes { stagger: false } => "lockstep",
        }
    }
}

/// First-call per-request guess when a lane has not yet completed a staged
/// round: anchor plus ~3 drafts. Measured C2-C8 requests stage ~3-5 rows each.
pub(crate) const FALLBACK_VERIFY_ROWS_PER_REQUEST: f64 = 4.0;

/// Per-lane staged-row estimate from each lane's most recent staged round row
/// total (`recent_lane_rows[lane]`; rows actually staged in that lane's last
/// round, padding included). A lane with no observed round uses a realistic
/// `active_requests * 4` row fallback instead of the draft width's worst-case
/// ceiling; each lane is bounded by `decode_rows`.
pub(crate) fn estimate_lane_rows(
    recent_lane_rows: [u32; 2],
    active_requests_per_lane: [usize; 2],
    decode_rows: usize,
) -> [f64; 2] {
    [0usize, 1].map(|lane| {
        let active_count = active_requests_per_lane[lane];
        if active_count == 0 { return 0.0; }
        let observed = f64::from(recent_lane_rows[lane]);
        let rows = if observed > 0.0 {
            observed
        } else {
            active_count as f64 * FALLBACK_VERIFY_ROWS_PER_REQUEST
        };
        rows.clamp(0.0, decode_rows as f64)
    })
}

/// Estimate effective verify rows per request from the per-lane estimates
/// above, bounded so the busier lane's batch fits `decode_rows`.
pub(crate) fn estimate_verify_rows(
    recent_lane_rows: [u32; 2],
    active_requests_per_lane: [usize; 2],
    decode_rows: usize,
) -> f64 {
    let rows = estimate_lane_rows(recent_lane_rows, active_requests_per_lane, decode_rows);
    let mut total_rows = 0.0f64;
    let mut total_active = 0usize;
    for lane in 0..2 {
        let active_count = active_requests_per_lane[lane];
        total_rows += rows[lane];
        total_active += active_count;
    }
    if total_active == 0 { return 0.0; }
    let busiest_lane = active_requests_per_lane[0].max(active_requests_per_lane[1]).max(1);
    let cap = (decode_rows as f64 / busiest_lane as f64).max(0.0);
    (total_rows / total_active as f64).max(0.0).min(cap)
}

fn finite_rows(rows: f64) -> f64 {
    if rows.is_finite() && rows > 0.0 { rows } else { 0.0 }
}

/// Estimated per-lane staged rows from the scalar per-request `rows_est`.
pub(crate) fn lane_rows_from_est(active_requests_per_lane: [usize; 2], rows_est: f64) -> [f64; 2] {
    let per_request = finite_rows(rows_est);
    [
        if active_requests_per_lane[0] > 0 { per_request * active_requests_per_lane[0] as f64 } else { 0.0 },
        if active_requests_per_lane[1] > 0 { per_request * active_requests_per_lane[1] as f64 } else { 0.0 },
    ]
}

/// Model estimates logged with each layout evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ModelTimes {
    pub active_requests_per_lane: [usize; 2],
    pub rows_per_lane: [f64; 2],
    pub lock_us: f64,
    pub stagger_us: f64,
    pub merge_us: f64,
}

/// Model times for the current active decoding counts and explicit per-lane rows.
pub(crate) fn model_times_for_rows(active_requests_per_lane: [usize; 2],
    rows_per_lane: [f64; 2], config: &StaggerConfig) -> ModelTimes {
    let model = &config.model;
    ModelTimes {
        active_requests_per_lane,
        rows_per_lane,
        lock_us: model.lockstep_us(rows_per_lane),
        stagger_us: model.stagger_us(rows_per_lane),
        merge_us: model.merge_us(rows_per_lane[0] + rows_per_lane[1]),
    }
}

/// Model times for the current active decoding counts and scalar rows estimate.
pub(crate) fn model_times(active_requests_per_lane: [usize; 2], rows_est: f64,
    config: &StaggerConfig) -> ModelTimes {
    let rows = lane_rows_from_est(active_requests_per_lane, rows_est);
    model_times_for_rows(active_requests_per_lane, rows, config)
}

fn plan_time(plan: LayoutPlan, merge_us: f64, lock_us: f64, stagger_us: f64) -> f64 {
    match plan {
        LayoutPlan::Single => f64::INFINITY,
        LayoutPlan::Merged => merge_us,
        LayoutPlan::Lanes { stagger: true } => stagger_us,
        LayoutPlan::Lanes { stagger: false } => lock_us,
    }
}

/// Choose the decode layout for one drained decode call.
///
/// * Only one populated lane (or <=1 active request): existing [`LayoutPlan::Single`].
/// * Config disabled: existing two-lane lockstep (or single), no migration.
/// * Enabled, both lanes populated:
///   - [`LayoutPlan::Lanes { stagger: true }`] when `active >= max(min_active, 2)`,
///     lane rows are within the model guard, and
///     `T_lock - T_stagger > stagger_margin * T_lock` while stagger is not
///     slower than merge;
///   - otherwise [`LayoutPlan::Merged`] when capacity/row budget admit a merged
///     lane and `T_merge` beats the available two-lane layout by
///     `merged_margin`;
///   - otherwise existing [`LayoutPlan::Lanes { stagger: false }`] lockstep.
/// * `previous` applies hysteresis: a structurally valid previous plan is kept
///   when its predicted time is within `hysteresis` of the new target.
pub(crate) fn plan_layout(
    active_requests_per_lane: [usize; 2],
    rows_per_lane: [f64; 2],
    decode_rows: usize,
    capacity: usize,
    config: &StaggerConfig,
    previous: Option<LayoutPlan>,
) -> LayoutPlan {
    let active_total = active_requests_per_lane[0].saturating_add(active_requests_per_lane[1]);
    let both_lanes = active_requests_per_lane[0] > 0 && active_requests_per_lane[1] > 0;
    if active_total <= 1 || !both_lanes {
        return LayoutPlan::Single;
    }
    if !config.enabled {
        return LayoutPlan::Lanes { stagger: false };
    }
    if config.force {
        return LayoutPlan::Lanes { stagger: true };
    }
    let rows = [
        if active_requests_per_lane[0] > 0 { finite_rows(rows_per_lane[0]) } else { 0.0 },
        if active_requests_per_lane[1] > 0 { finite_rows(rows_per_lane[1]) } else { 0.0 },
    ];
    let total_rows = rows[0] + rows[1];
    let model = config.model;
    let t_merge = model.merge_us(total_rows);
    let t_lock = model.lockstep_us(rows);
    let t_stagger = model.stagger_us(rows);

    let merged_fits = active_total <= capacity
        && total_rows > 0.0
        && total_rows <= decode_rows as f64;
    let rows_in_guard = rows[0] > 0.0
        && rows[1] > 0.0
        && rows[0] >= config.min_stagger_rows
        && rows[0] <= config.max_stagger_rows
        && rows[1] >= config.min_stagger_rows
        && rows[1] <= config.max_stagger_rows;
    let staggering_structurally_allowed = active_total >= config.min_active.max(2)
        && rows_in_guard
        && rows[0] <= decode_rows as f64
        && rows[1] <= decode_rows as f64;

    let stagger_candidate = staggering_structurally_allowed
        && t_lock > 0.0
        && (t_lock - t_stagger) > config.stagger_margin * t_lock
        && t_stagger <= t_merge;

    let mut target = LayoutPlan::Lanes { stagger: false };
    if stagger_candidate {
        target = LayoutPlan::Lanes { stagger: true };
    } else if merged_fits {
        let baseline = if staggering_structurally_allowed {
            t_lock.min(t_stagger)
        } else {
            t_lock
        };
        if baseline > 0.0 && t_merge < baseline * (1.0 - config.merged_margin) {
            target = LayoutPlan::Merged;
        }
    }

    if let Some(previous) = previous {
        // `Single` is only valid for <=1 populated lane, which returned above.
        let previous_valid = match previous {
            LayoutPlan::Single => false,
            LayoutPlan::Merged => merged_fits,
            LayoutPlan::Lanes { stagger: true } => staggering_structurally_allowed,
            LayoutPlan::Lanes { stagger: false } => true,
        };
        if previous_valid && previous != target {
            let previous_time = plan_time(previous, t_merge, t_lock, t_stagger);
            let target_time = plan_time(target, t_merge, t_lock, t_stagger);
            let band = (1.0 + config.hysteresis.max(0.0)).max(0.0);
            if previous_time <= target_time * band {
                return previous;
            }
        }
    }
    target
}

/// Convenience wrapper for the scheduler's scalar `rows_est` (effective verify
/// rows per request): lane rows are `active_per_lane[i] * rows_est`.
pub(crate) fn plan_layout_rows_est(
    active_requests_per_lane: [usize; 2],
    rows_est: f64,
    decode_rows: usize,
    capacity: usize,
    config: &StaggerConfig,
    previous: Option<LayoutPlan>,
) -> LayoutPlan {
    let rows = lane_rows_from_est(active_requests_per_lane, rows_est);
    plan_layout(active_requests_per_lane, rows, decode_rows, capacity, config, previous)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTOK: f64 = 2.44;
    const R_EST: f64 = 3.4;

    fn close(actual: f64, expected: f64, eps: f64) {
        assert!((actual - expected).abs() <= eps,
            "expected {expected} +/- {eps}, got {actual}");
    }

    fn throughput(active: usize, layer_time_us: f64) -> f64 {
        active as f64 * RTOK / (40.0 * layer_time_us * 1e-6)
    }

    fn config_enabled(min_active: usize) -> StaggerConfig {
        StaggerConfig { enabled: true, min_active, ..StaggerConfig::default() }
    }

    #[test]
    fn model_regression_matches_design_table_c2_c4_c8_c16() {
        let model = WaveModel::DEFAULT;
        // (N, r_lane, C, S, W, T_merge, T_lock, T_stagger,
        //  tps_merge, tps_lock, tps_stagger) from Overlap-design.md §2.3.
        let table = [
            (2usize, 3.4, 255.0, 373.0, 83.0, 968.0, 1031.0, 912.0, 126.0, 118.0, 134.0),
            (4, 6.8, 303.0, 573.0, 93.0, 1483.0, 1461.0, 1331.0, 165.0, 167.0, 183.0),
            (8, 13.6, 398.0, 974.0, 111.0, 2512.0, 2320.0, 2169.0, 194.0, 210.0, 225.0),
            (16, 27.2, 589.0, 1776.0, 147.0, 4571.0, 4039.0, 3846.0, 214.0, 242.0, 254.0),
        ];
        for (n, r, c, s, w, merge, lock, stagger, tps_merge, tps_lock, tps_stagger) in table {
            close(model.chain_us(r), c, 1.2);
            close(model.spark_us(r), s, 2.0);
            close(model.wire_us(r), w, 1.0);
            let m = model.merge_us(2.0 * r);
            let l = model.lockstep_equal_us(r);
            let st = model.stagger_equal_us(r);
            close(m, merge, 4.0);
            close(l, lock, 4.0);
            close(st, stagger, 4.0);
            close(throughput(n, m), tps_merge, 1.2);
            close(throughput(n, l), tps_lock, 1.2);
            close(throughput(n, st), tps_stagger, 1.0);
            // Percentages printed by the design table.
            let stagger_vs_lock = (throughput(n, st) / throughput(n, l) - 1.0) * 100.0;
            let lock_vs_merge = (throughput(n, l) / throughput(n, m) - 1.0) * 100.0;
            let expected_stagger = match n { 2 => 13.1, 4 => 9.8, 8 => 7.0, _ => 5.0 };
            let expected_lock = match n { 2 => -6.1, 4 => 1.5, 8 => 8.3, _ => 13.2 };
            close(stagger_vs_lock, expected_stagger, 0.25);
            close(lock_vs_merge, expected_lock, 0.25);
        }
        // C1 anchor: R=5.13 rows/round measured layer fit ~846 us / 72 tok/s;
        // the model's single-wave fit is ~842 us.
        let c1 = model.wave_us(5.13);
        close(c1, 842.1, 1.0);
        close(throughput(1, c1), 72.3, 0.6);
        // Wave fit approximation stated in the design.
        close(model.wave_us(6.8), 453.8 + 75.7 * 6.8, 1e-9);
    }

    #[test]
    fn planner_regression_table_c1_c2_c4_c8_c16() {
        let rows = [R_EST, R_EST];
        // C1: only one request/lane populated -> existing single lane path.
        let c1 = plan_layout([1, 0], [R_EST, 0.0], 64, 32, &config_enabled(4), None);
        assert_eq!(c1, LayoutPlan::Single);
        assert!(c1.is_single());
        assert_eq!(c1.name(), "single");

        // C2 with default min_active=4: stagger not allowed yet; merged beats
        // lockstep by 6.1% and fits, so the merged fallback is selected.
        let c2 = plan_layout([1, 1], rows, 64, 32, &config_enabled(4), None);
        assert_eq!(c2, LayoutPlan::Merged);
        assert!(c2.is_merged());
        assert_eq!(c2.name(), "merged");
        // C2 A/B sensitivity with MIN_ACTIVE=2: ideal anti-phase wins.
        let c2_min2 = plan_layout([1, 1], rows, 64, 32, &config_enabled(2), None);
        assert_eq!(c2_min2, LayoutPlan::Lanes { stagger: true });
        assert_eq!(c2_min2.name(), "stagger");

        // C4 and C8: both lanes populated, min_active met, lane rows within
        // the model guard, lockstep->stagger gain 9.8%/7.0% > 2% margin.
        let c4 = plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 64, 32, &config_enabled(4), None);
        assert_eq!(c4, LayoutPlan::Lanes { stagger: true });
        let c8 = plan_layout([4, 4], [4.0 * R_EST, 4.0 * R_EST], 64, 32, &config_enabled(4), None);
        assert_eq!(c8, LayoutPlan::Lanes { stagger: true });

        // C16 r_lane=27.2 > max_stagger_rows=20: default fallback is lockstep
        // (merged predicts slower than lockstep here). The model itself still
        // predicts the +5.0% stagger-vs-lock gain when the row guard is widened.
        let c16 = plan_layout([8, 8], [8.0 * R_EST, 8.0 * R_EST], 64, 32, &config_enabled(4), None);
        assert_eq!(c16, LayoutPlan::Lanes { stagger: false });
        assert_eq!(c16.name(), "lockstep");
        let widened = StaggerConfig { max_stagger_rows: 64.0, ..config_enabled(4) };
        let c16_widened = plan_layout([8, 8], [8.0 * R_EST, 8.0 * R_EST], 64, 32, &widened, None);
        assert_eq!(c16_widened, LayoutPlan::Lanes { stagger: true });
    }

    #[test]
    fn disabled_config_preserves_existing_single_and_lockstep_layouts() {
        let disabled = StaggerConfig::default();
        assert!(!disabled.enabled);
        assert_eq!(plan_layout([1, 0], [R_EST, 0.0], 64, 32, &disabled, None), LayoutPlan::Single);
        assert_eq!(plan_layout([1, 1], [R_EST, R_EST], 64, 32, &disabled, None),
            LayoutPlan::Lanes { stagger: false });
        assert_eq!(plan_layout([4, 4], [4.0 * R_EST, 4.0 * R_EST], 64, 32, &disabled, None),
            LayoutPlan::Lanes { stagger: false });
    }

    #[test]
    fn rows_est_wrapper_matches_explicit_lane_rows() {
        let config = config_enabled(4);
        let explicit = plan_layout([2, 1], [2.0 * R_EST, R_EST], 64, 32, &config, None);
        let wrapper = plan_layout_rows_est([2, 1], R_EST, 64, 32, &config, None);
        assert_eq!(explicit, wrapper);
        let disabled = StaggerConfig::default();
        assert_eq!(plan_layout_rows_est([2, 1], 0.0, 64, 32, &disabled, None),
            LayoutPlan::Lanes { stagger: false });
    }

    #[test]
    fn merged_fallback_obeys_capacity_rows_and_never_drops_a_lane() {
        let config = config_enabled(4); // C2: stagger disallowed, merge wins model
        // Two active requests need one-lane capacity >= 2; capacity 1 refuses merge.
        assert_eq!(plan_layout([1, 1], [R_EST, R_EST], 64, 1, &config, None),
            LayoutPlan::Lanes { stagger: false });
        // Total rows 6.8 exceed a 6-row budget -> keep two lanes.
        assert_eq!(plan_layout([1, 1], [R_EST, R_EST], 6, 32, &config, None),
            LayoutPlan::Lanes { stagger: false });
        // Both limits satisfy -> merged.
        assert_eq!(plan_layout([1, 1], [R_EST, R_EST], 7, 2, &config, None),
            LayoutPlan::Merged);
        // C4 lane rows 6.8 exceed a 6-row budget; stagger cannot fit and the
        // merged total also cannot, so fallback is lockstep rather than
        // dropping a lane.
        assert_eq!(plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 6, 32, &config, None),
            LayoutPlan::Lanes { stagger: false });
    }

    #[test]
    fn stagger_row_guard_applies_to_both_unequal_lanes() {
        let config = config_enabled(2);
        // Larger lane is inside the model band, smaller lane is below the
        // lower guard: the unequal split must not select stagger.
        let below = plan_layout([1, 2], [1.0, 4.0], 64, 32, &config, None);
        assert!(!below.stagger_enabled(), "below-min lane selected stagger: {below:?}");
        // Mirrored upper guard: the smaller lane is valid, the larger is not.
        let above = plan_layout([2, 2], [4.0, 20.1], 64, 32, &config, None);
        assert!(!above.stagger_enabled(), "above-max lane selected stagger: {above:?}");
        // Both lanes inside the band still admit stagger for an unequal split.
        let valid = plan_layout([1, 2], [3.0, 4.0], 64, 32, &config, None);
        assert_eq!(valid, LayoutPlan::Lanes { stagger: true });
    }

    #[test]
    fn stagger_row_guards_and_min_active() {
        let config = config_enabled(4);
        // Below min_active.
        assert_eq!(plan_layout([1, 2], [R_EST, 2.0 * R_EST], 64, 32, &config, None),
            LayoutPlan::Merged);
        // Rows below the model lower guard (r=1.0): no stagger.
        let tiny = plan_layout([2, 2], [1.0, 1.0], 64, 32, &config, None);
        assert!(!tiny.stagger_enabled());
        // Rows above the model upper guard (r=20.1): no stagger.
        let huge = plan_layout([2, 2], [20.1, 20.1], 64, 32, &config, None);
        assert!(!huge.stagger_enabled());
        // Non-finite/zero row hints cannot select stagger/merge.
        assert_eq!(plan_layout([2, 2], [0.0, 0.0], 64, 32, &config, None),
            LayoutPlan::Lanes { stagger: false });
        assert_eq!(plan_layout([2, 2], [f64::NAN, f64::INFINITY], 64, 32, &config, None),
            LayoutPlan::Lanes { stagger: false });
    }

    #[test]
    fn hysteresis_retains_previous_plan_only_within_band_and_when_still_valid() {
        // Disable stagger's entry via a high margin at C4: target is lockstep,
        // but a previous stagger plan is faster than lockstep so hysteresis
        // keeps it while the structural row guard still holds.
        let high_margin = StaggerConfig { stagger_margin: 0.15, ..config_enabled(4) };
        let target = plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 64, 32, &high_margin, None);
        assert_eq!(target, LayoutPlan::Lanes { stagger: false });
        let kept = plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 64, 32, &high_margin,
            Some(LayoutPlan::Lanes { stagger: true }));
        assert_eq!(kept, LayoutPlan::Lanes { stagger: true });
        // Outside the structural row guard the previous stagger is invalid.
        let invalid = plan_layout([2, 2], [21.0, 21.0], 64, 32, &high_margin,
            Some(LayoutPlan::Lanes { stagger: true }));
        assert_eq!(invalid, LayoutPlan::Lanes { stagger: false });

        // Previous merged at C4: target lockstep when stagger is disabled by
        // margin; merged is 1.6% slower than lockstep. Hysteresis 1% switches,
        // 2% retains.
        let switch = plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 64, 32, &high_margin,
            Some(LayoutPlan::Merged));
        assert_eq!(switch, LayoutPlan::Lanes { stagger: false });
        let retain = StaggerConfig { hysteresis: 0.02, ..high_margin };
        let retained = plan_layout([2, 2], [2.0 * R_EST, 2.0 * R_EST], 64, 32, &retain,
            Some(LayoutPlan::Merged));
        assert_eq!(retained, LayoutPlan::Merged);
        // A previous merged plan is invalid once the merged batch exceeds rows.
        let over_budget = plan_layout([2, 2], [10.0, 9.0], 18, 32, &retain,
            Some(LayoutPlan::Merged));
        assert_ne!(over_budget, LayoutPlan::Merged);
    }

    #[test]
    fn config_parse_accepts_on_off_spellings_and_rejects_invalid() {
        let defaults = StaggerConfig::parse(None, None).unwrap();
        assert!(!defaults.enabled);
        assert_eq!(defaults.min_active, 4);
        for on in ["on", "ON", "1", "true", "Yes"] {
            assert!(StaggerConfig::parse(Some(on), None).unwrap().enabled, "{on}");
        }
        for off in ["off", "OFF", "0", "false", "no", ""] {
            assert!(!StaggerConfig::parse(Some(off), None).unwrap().enabled, "{off}");
        }
        let two = StaggerConfig::parse(Some("on"), Some("2")).unwrap();
        assert!(two.enabled && !two.force && two.min_active == 2);
        let forced = StaggerConfig::parse(Some("force"), None).unwrap();
        assert!(forced.enabled && forced.force);
        assert!(StaggerConfig::parse(Some("maybe"), None).is_err());
        assert!(StaggerConfig::parse(Some("on"), Some("0")).is_err());
        assert!(StaggerConfig::parse(Some("on"), Some("4097")).is_err());
        assert!(StaggerConfig::parse(Some("on"), Some("two")).is_err());
    }

    #[test]
    fn verify_rows_estimate_uses_recent_lane_rows_or_active_times_four_fallback() {
        // No observed lane round: each active request falls back to 4 rows.
        close(estimate_verify_rows([0, 0], [2, 2], 64), 4.0, 1e-9);
        close(estimate_verify_rows([0, 0], [4, 4], 64), 4.0, 1e-9);
        // Observed per-lane staged totals are divided by the active decoding rows.
        close(estimate_verify_rows([8, 16], [2, 2], 64), 6.0, 1e-9);
        close(estimate_verify_rows([8, 0], [2, 2], 64), 4.0, 1e-9);
        // Busiest lane has 4 requests and budget 8 rows -> 2 rows/request cap.
        close(estimate_verify_rows([10, 10], [4, 3], 8), 2.0, 1e-9);
        close(estimate_verify_rows([0, 0], [1, 1], 0), 0.0, 1e-9);
        close(estimate_verify_rows([0, 0], [0, 0], 64), 0.0, 1e-9);
    }

    #[test]
    fn force_mode_always_staggers_when_both_lanes_are_populated() {
        let forced = StaggerConfig::parse(Some("force"), None).unwrap();
        let impossible = StaggerConfig { min_active: 999, min_stagger_rows: 100.0,
            max_stagger_rows: 0.1, ..forced };
        assert_eq!(plan_layout([2, 2], [1.0, 1.0], 64, 32, &impossible, None),
            LayoutPlan::Lanes { stagger: true });
        assert_eq!(plan_layout([4, 4], [100.0, 100.0], 64, 32, &impossible,
            Some(LayoutPlan::Merged)), LayoutPlan::Lanes { stagger: true });
        assert_eq!(plan_layout([1, 0], [4.0, 0.0], 64, 32, &forced, None), LayoutPlan::Single);
        assert_eq!(plan_layout([0, 2], [0.0, 8.0], 64, 32, &forced, None), LayoutPlan::Single);
        let times = model_times([2, 2], 4.0, &forced);
        close(times.rows_per_lane[0], 8.0, 1e-9);
        close(times.merge_us, forced.model.wave_us(16.0), 1e-9);
        close(times.lock_us, forced.model.lockstep_us([8.0, 8.0]), 1e-9);
        close(times.stagger_us, forced.model.stagger_us([8.0, 8.0]), 1e-9);
    }
}
