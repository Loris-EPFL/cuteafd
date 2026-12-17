//! The `history` policy keeps the leading drafts while the cumulative product of
//! their calibrated per-position acceptance probabilities stays above one cut,
//! plus one explore (#2460, TJ 2026-11-23). Every per-token score (trained heads
//! and raw candidate probabilities alike) is calibrated by one online
//! per-position Platt fit trained on verifier-reached positions. Token-only
//! drafters multiply their rolling per-position acceptance history, with a
//! server prior fading over the first three request rounds. History copies keep
//! their per-position rule.
//!
//! Plan before drafting, refine from the actual scores, optionally extend with
//! an agreeing copy, then settle the verify-row budget by highest next score
//! while preserving each request's prefix. Learn only from target-judged rows.
use serde::Serialize;
use std::collections::{HashMap, VecDeque};

/// Verify rounds of a request's own history.
pub const REQUEST_WINDOW: usize = 8;
/// Rounds that reached a position, server wide.
pub const SERVER_WINDOW: usize = 256;
/// Initial server pseudo-rounds before request-local evidence takes over.
/// V4.1 full-trace card-order replay (20 requests/content):
/// fade | prose tokens/rows | code-after-prose tokens/rows | mixed tokens/rows
/// none | 1.97/6.77         | 4.96/6.61                    | 2.84/6.93
/// 8    | 1.71/1.99         | 4.68/5.58                    | 2.50/3.20
/// 3    | 1.70/1.84         | 4.65/5.41                    | 2.47/2.96
/// 1    | 1.70/1.73         | 4.64/5.36                    | 2.43/2.77
pub const PRIOR_STRENGTH: f64 = 8.;
/// Completed verify rounds until server influence is exactly zero.
pub const FADE_ROUNDS: u64 = 3;
/// A neural prefix is kept while the product of its calibrated probabilities is
/// above this; a copy position while its own probability is (#2460: one cut for
/// every family and score source).
pub const KEEP_CUT: f64 = 0.3;
/// `DRAFT_POLICY=clamped` (TJ, 2026-11-23, "the fitted ratio rule"): the same
/// calibrated product keep as `history`, but each round's cut is
/// `clamp(K / (x + M), LO, HI)`, where `x` is the round's non-row time per
/// request over its per-row time, learned online per context band from the
/// engine's own round times (see [`RoundCost`]). Refit approved by TJ on
/// 2026-11-23 over the #2460 fixed-7 replay of 2026-11-22
/// (`peerswarm.state/caches/speculation-dataset/2026-11-22/analysis4/refit.txt`,
/// `refit_clamped.py`): full product sweep 0.1..0.9, measured-table pricing,
/// 25/25/30/20 context mix, six scored families; score 0.9911 of the per-cell
/// best cut, held-out (fit 4 families, score 2, 15 rotations) mean 0.9898.
/// Replaces the first fit K = 3.8, M = 2, LO = 0.3, HI = 0.6 (sweep edge at
/// 0.6). Second refit (#2460, 2026-11-23) on the live 7-card A/B traces: round
/// time is concave in rows (C8-C16 save 0.2-1.8 ms per removed row against the
/// band line's 0.6-4.3), so the line overprices rows at high concurrency and
/// K = 3.4, HI = 0.7 cut drafts that paid (Qwen4 C8 0.92). K = 2, HI = 0.45
/// scores worst card 0.996, mean 1.0095 of `history` in counterfactual replay
/// (error vs the measured A/B -0.009 +- 0.029). A refit changes these four.
pub mod clamped {
    pub const K: f64 = 2.;
    pub const M: f64 = 1.;
    pub const LO: f64 = 0.3;
    pub const HI: f64 = 0.45;
    /// Rounds a context band needs before its line sets the cut (before that: [`super::KEEP_CUT`]).
    pub const WARM_ROUNDS: u32 = 32;
    // The fit's x: (N / requests) / e, with (N, e) the OLS line of round time
    // against verify rows through the band's per-row-count medians.
}

/// Server rate of a neural position nobody has reached yet.
pub const NEURAL_COLD_RATE: f64 = 1.;
/// Server rate of an unreached copy position: below KEEP_CUT=0.3 so a
/// cold agreeing copy verifies only its explored first row, never all 32.
pub const COPY_COLD_RATE: f64 = 0.25;

/// What a drafter reports per drafted position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HeadScore {
    /// No per-token score; use position history.
    None,
    /// The head's raw logit.
    Logit,
    /// The head's sigmoid.
    Probability,
    /// Raw, uncalibrated probability from the drafter's token selector.
    CandidateProbability,
}

impl HeadScore {
    /// Every per-token score gets the online per-position calibration.
    fn scored(self) -> bool { !matches!(self, Self::None) }
}

/// Everything a drafter declares to the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterSpec {
    /// Native block: the most positions one draft pass proposes.
    pub block: usize,
    pub head: HeadScore,
    /// Most copy positions a history copy may add past the neural draft.
    pub copy: usize,
}

/// `DRAFT_POLICY` and the `DRAFT_LENGTH` measurement override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftControl {
    History,
    /// Verify this many positions every round (capped by block, room and rows).
    Fixed(usize),
    /// Verify no drafts.
    Off,
}

impl DraftControl {
    pub fn label(self) -> String {
        match self {
            Self::History => "history".into(),
            Self::Fixed(n) => format!("fixed {n}"),
            Self::Off => "off".into(),
        }
    }
}

/// One request's verified round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftOutcome {
    pub id: u64,
    /// Drafted positions the target verified (anchor excluded).
    pub proposed: usize,
    /// Leading drafted positions the target accepted.
    pub accepted: usize,
    /// Verification stopped for a reason other than a miss.
    pub censored: bool,
}

/// Which estimate a position belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Track {
    Neural,
    Copy,
}

/// One planned position as the policy saw it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PositionTrace {
    pub track: Track,
    /// Zero-based position within its track.
    pub position: usize,
    /// Per-position history estimate, whether used for planning or not.
    pub p: f64,
    /// Per-token score used by scored drafters.
    pub score: Option<f64>,
    /// The request's accepted and reached rounds at this position.
    pub accepted: u32,
    pub reached: u32,
    /// The server rate and how many rounds it rests on.
    pub server: f64,
    pub server_reached: u32,
    /// Verified past the stop.
    pub explore: bool,
    /// Raw head score and its calibrated probability, where the drafter has a head.
    pub head: Option<f32>,
    pub calibrated: Option<f64>,
    /// What the target said: accepted, rejected, or not reached.
    pub outcome: Option<bool>,
}

/// One request's round.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RequestTrace {
    pub id: u64,
    /// HTTP identity attached by the serving adapter, absent in offline replays.
    pub request_id: Option<String>,
    pub room: usize,
    /// Leading neural positions above the cut.
    pub keep: usize,
    /// Neural and copy positions granted under the row budget.
    pub neural: usize,
    pub copy: usize,
    pub proposed: usize,
    pub accepted_drafts: usize,
    pub censored: bool,
    pub positions: Vec<PositionTrace>,
}

/// One observed round, for `SPECULATION_TRACE`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RoundTrace {
    pub policy: String,
    pub block: usize,
    /// Request rounds observed so far, and how many of them verified at most one
    /// draft although they had room for more: the share a card reads to tell a
    /// short-drafting workload from a locked estimate.
    pub rounds: u64,
    pub short_rounds: u64,
    pub short_share: f64,
    /// Explores judged and accepted so far.
    pub explored: u64,
    pub explore_accepted: u64,
    pub requests: Vec<RequestTrace>,
}

/// Lifetime counters for `/v1/stats`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DraftHistoryStats {
    /// Request rounds observed.
    pub rounds: u64,
    pub verified_drafts: u64,
    pub accepted_drafts: u64,
    /// Request rounds that verified at most one draft although they had room for more.
    pub short_rounds: u64,
    /// Explore positions verified, and how many the target accepted.
    pub explored: u64,
    pub explore_accepted: u64,
    /// Positions the row budget removed from plans.
    pub budget_cut: u64,
    /// Request rounds by verified draft count.
    pub length_histogram: Vec<u64>,
    pub position_reached: Vec<u64>,
    pub position_accepted: Vec<u64>,
    pub copy_reached: Vec<u64>,
    pub copy_accepted: Vec<u64>,
}

impl DraftHistoryStats {
    /// Share of request rounds that verified at most one draft with room for more.
    pub fn short_share(&self) -> f64 {
        if self.rounds == 0 { 0. } else { self.short_rounds as f64 / self.rounds as f64 }
    }
}

/// The last `SERVER_WINDOW` outcomes of one position.
#[derive(Clone, Debug)]
struct Window {
    bits: [u64; SERVER_WINDOW / 64],
    len: usize,
    next: usize,
    ones: usize,
}

impl Window {
    fn new() -> Self { Self { bits: [0; SERVER_WINDOW / 64], len: 0, next: 0, ones: 0 } }

    fn push(&mut self, accepted: bool) {
        let (word, bit) = (self.next / 64, 1u64 << (self.next % 64));
        if self.len == SERVER_WINDOW {
            self.ones -= usize::from(self.bits[word] & bit != 0);
        } else {
            self.len += 1;
        }
        if accepted {
            self.bits[word] |= bit;
            self.ones += 1;
        } else {
            self.bits[word] &= !bit;
        }
        self.next = (self.next + 1) % SERVER_WINDOW;
    }

    fn rate(&self, cold: f64) -> f64 {
        if self.len == 0 { cold } else { self.ones as f64 / self.len as f64 }
    }
}

/// Online Platt scaling `p = sigmoid(a * logit + b)` by a Newton step on the
/// log-loss with a decayed information matrix (a running fit over the last
/// few hundred reached positions).
#[derive(Clone, Copy, Debug)]
struct Platt {
    theta: [f64; 2],
    information: [[f64; 2]; 2],
}

const PLATT_DECAY: f64 = 0.998;
const PLATT_PRIOR: f64 = 2.;

impl Platt {
    fn new() -> Self { Self { theta: [1., 0.], information: [[PLATT_PRIOR, 0.], [0., PLATT_PRIOR]] } }

    fn apply(&self, logit: f64) -> f64 {
        let z = self.theta[0] * logit + self.theta[1];
        1. / (1. + (-z).exp())
    }

    fn observe(&mut self, logit: f64, accepted: bool) {
        let x = [logit, 1.];
        let p = self.apply(logit);
        let outcome = f64::from(u8::from(accepted));
        let curvature = (p * (1. - p)).max(0.02);
        for i in 0..2 {
            for j in 0..2 {
                self.information[i][j] = PLATT_DECAY * self.information[i][j] + curvature * x[i] * x[j];
            }
            // Stay well conditioned when one direction is unexcited (a constant score).
            self.information[i][i] = self.information[i][i].max(1e-3);
        }
        let [[a, b], [c, d]] = self.information;
        let determinant = a * d - b * c;
        if !(determinant.is_finite() && determinant > 1e-12) { return; }
        let gradient = [(outcome - p) * x[0], outcome - p];
        let step = [(d * gradient[0] - b * gradient[1]) / determinant,
            (a * gradient[1] - c * gradient[0]) / determinant];
        // Slope in [0, 3]: calibration may flatten a head, never invert it.
        self.theta[0] = (self.theta[0] + step[0].clamp(-1., 1.)).clamp(0., 3.);
        self.theta[1] = (self.theta[1] + step[1].clamp(-2., 2.)).clamp(-8., 8.);
    }
}

/// One verify round of a request: positions reached and accepted per track.
#[derive(Clone, Copy, Debug, Default)]
struct Round {
    reached: [u8; 2],
    accepted: [u8; 2],
}

/// A position's inputs at plan time.
#[derive(Clone, Copy, Debug)]
struct Planned {
    p: f64,
    score: Option<f64>,
    /// The engine's online calibration of this position's per-token score.
    calibrated: Option<f64>,
    accepted: u32,
    reached: u32,
    server: f64,
    server_reached: u32,
}

/// A request's plan between `plan` and `observe`.
#[derive(Clone, Debug, Default)]
struct Pending {
    room: usize,
    keep: usize,
    /// Planned positions per track, and how many of them the budget granted.
    planned: [Vec<Planned>; 2],
    granted: [usize; 2],
    head: Vec<f32>,
    /// Copy candidates explicitly configured for this round's union-priced
    /// allocation (`DraftHistory::set_copy_plan`), or `None` for no copy rows.
    copy_plan: Option<CopyPlan>,
}

/// Preplanned copy rows that may follow a request's neural prefix in one
/// union-priced round. `probabilities` are the conditional per-copy-row
/// acceptance probabilities; empty selects the policy's own history copy track.
#[derive(Clone, Debug, PartialEq)]
struct CopyPlan {
    min_neural: usize,
    max_neural: usize,
    window_len: usize,
    max_rows: usize,
    probabilities: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct Request {
    completed_rounds: u64,
    rounds: VecDeque<Round>,
    pending: Option<Pending>,
}

impl Request {
    fn prior_strength(&self) -> f64 {
        PRIOR_STRENGTH * (FADE_ROUNDS.saturating_sub(self.completed_rounds) as f64 / FADE_ROUNDS as f64)
    }

    /// (accepted, reached) rounds of `position` in the request's window.
    fn counts(&self, track: usize, position: usize) -> (u32, u32) {
        let (mut accepted, mut reached) = (0, 0);
        for round in &self.rounds {
            reached += u32::from(usize::from(round.reached[track]) > position);
            accepted += u32::from(usize::from(round.accepted[track]) > position);
        }
        (accepted, reached)
    }
}

const NEURAL: usize = 0;
const COPY: usize = 1;
const SCORE_BINS: usize = 8;

fn score_bin(kind: HeadScore, score: f32) -> usize {
    let raw = match kind {
        HeadScore::Probability | HeadScore::CandidateProbability => f64::from(score),
        _ => 1. / (1. + (-f64::from(score)).exp()),
    };
    ((raw * SCORE_BINS as f64) as usize).min(SCORE_BINS - 1)
}

/// The neural keep cut each round uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CutRule {
    /// `history`: [`KEEP_CUT`] every round.
    #[default]
    Fixed,
    /// `clamped`: `clamp(K / (x + M), LO, HI)` from the online round cost.
    Clamped,
}

/// Context bands of the online round cost (committed context in tokens).
pub const COST_BANDS: [usize; 4] = [2048, 12288, 49152, usize::MAX];

fn band_of(context: usize) -> usize { COST_BANDS.iter().position(|&edge| context < edge).unwrap_or(COST_BANDS.len() - 1) }

/// Online round cost per context band, as the clamped fit defines it (main,
/// 2026-11-23, `analysis3/fit_clamped.py`): an ordinary least-squares line
/// t = N + e*rows through the band's round-time table, one point per verify-row
/// count. Each point is an exponentially decayed mean of that row count's
/// recent round times, so the line follows the engine's current behaviour and
/// common row counts do not outweigh rare ones. No time tables, no per-card
/// constants. `x = (N / requests) / e`.
#[derive(Clone, Debug)]
pub struct RoundCost {
    bands: Vec<[Point; COST_ROWS]>,
    rounds: [u32; 4],
}

/// Row counts the table tracks (wider rounds share the last point).
pub const COST_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default)]
struct Point {
    /// Decayed sum of round seconds and decayed weight at this row count.
    sum: f64,
    weight: f64,
}

/// Weight a row count's earlier rounds keep per new round at that count.
const COST_DECAY: f64 = 0.9;
/// A row count enters the line once it has this much weight.
const COST_POINT_WEIGHT: f64 = 2.;

impl Default for RoundCost {
    fn default() -> Self { Self { bands: vec![[Point::default(); COST_ROWS]; 4], rounds: [0; 4] } }
}

impl RoundCost {
    /// One measured round of `rows` verify rows (anchors included) taking
    /// `seconds`, at its requests' mean committed `context`.
    pub fn observe(&mut self, context: usize, rows: usize, seconds: f64) {
        if rows == 0 || !(seconds.is_finite() && seconds > 0.) { return; }
        let band = band_of(context);
        let point = &mut self.bands[band][rows.min(COST_ROWS) - 1];
        point.sum = COST_DECAY * point.sum + seconds;
        point.weight = COST_DECAY * point.weight + 1.;
        self.rounds[band] = self.rounds[band].saturating_add(1);
    }

    /// (N, e) of the band's line, once warm and with a positive intercept and slope.
    pub fn line(&self, context: usize) -> Option<(f64, f64)> {
        let band = band_of(context);
        if self.rounds[band] < clamped::WARM_ROUNDS { return None; }
        let points: Vec<(f64, f64)> = self.bands[band].iter().enumerate()
            .filter(|(_, p)| p.weight >= COST_POINT_WEIGHT)
            .map(|(i, p)| ((i + 1) as f64, p.sum / p.weight)).collect();
        if points.len() < 2 { return None; }
        let n = points.len() as f64;
        let (mx, my) = (points.iter().map(|p| p.0).sum::<f64>() / n, points.iter().map(|p| p.1).sum::<f64>() / n);
        let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
        if sxx <= 0. { return None; }
        let e = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / sxx;
        let intercept = my - e * mx;
        (e > 0. && intercept > 0. && e.is_finite() && intercept.is_finite()).then_some((intercept, e))
    }

    /// The round's non-row time per request over its per-row time.
    pub fn ratio(&self, context: usize, requests: usize) -> Option<f64> {
        let (intercept, e) = self.line(context)?;
        Some(intercept / requests.max(1) as f64 / e)
    }

    /// The `clamped` cut for a round: [`KEEP_CUT`] until the band's line exists.
    pub fn cut(&self, context: usize, requests: usize) -> f64 {
        self.ratio(context, requests).map_or(KEEP_CUT,
            |x| (clamped::K / (x + clamped::M)).clamp(clamped::LO, clamped::HI))
    }
}

/// Batch rows at which [`VerifyPricing::row_ms`] is the marginal price of
/// one more verify row (the measured C1 +2 ms reference).
const VERIFY_PRICE_REF_ROWS: usize = 4;

// ExpertUnionCostModel constants (DeepSeek-V4.1-Flash: 384 experts, Top-6).
// `UNION_CONTIG_U` is the 40-layer Golden Teacher contiguous same-slot union
// curve; `UNION_CONTIG_EFF` is its effective-row equivalent under the
// coupon-collector occupancy `U(eff) = 384 * (1 - (1 - 6/384)^eff)`.
const UNION_NUM_EXPERTS: usize = 384;
const UNION_TOP_K: usize = 6;
const UNION_CONTIG_U: [f64; 7] = [0.0, 6.0, 10.5, 14.2, 17.5, 20.5, 23.0];
const UNION_CONTIG_EFF: [f64; 7] =
    [0.0, 1.0, 1.7604714, 2.3926466, 2.9618344, 3.4837432, 3.9219708];
const UNION_INDEP_EFF_WEIGHT: f64 = 0.82;
const UNION_OTHER_ROW_AVG_EFF: f64 = 0.72;
const UNION_TAIL_SAME_SLOT_EFF: f64 = 0.42;

/// Coupon-collector unique-expert occupancy for `eff_rows` independent rows.
fn expected_unique_experts(eff_rows: f64) -> f64 {
    if !eff_rows.is_finite() || eff_rows <= 0.0 { return 0.0; }
    let base = 1.0 - UNION_TOP_K as f64 / UNION_NUM_EXPERTS as f64;
    let u = UNION_NUM_EXPERTS as f64 * (1.0 - base.powf(eff_rows));
    if u.is_finite() { u.clamp(0.0, UNION_NUM_EXPERTS as f64) } else { UNION_NUM_EXPERTS as f64 }
}

/// Effective-row equivalent of `rows` contiguous same-slot rows. Beyond the
/// six-row Golden Teacher table use the other-row effective weight so that
/// reclassifying another row into the slot cannot lower existing occupancy.
fn contig_eff_rows(rows: usize) -> f64 {
    if rows == 0 { 0.0 }
    else if rows <= 6 { UNION_CONTIG_EFF[rows] }
    else { UNION_CONTIG_EFF[6] + (rows - 6) as f64 * UNION_OTHER_ROW_AVG_EFF }
}

/// Marginal effective-row weight of a candidate at `same_slot_depth`
/// (0 = independent root, 1..5 = contiguous draft rows, 6+ = tail slope).
fn eff_weight_for_depth(same_slot_depth: usize) -> f64 {
    if same_slot_depth == 0 { UNION_INDEP_EFF_WEIGHT }
    else if same_slot_depth <= 5 {
        UNION_CONTIG_EFF[same_slot_depth + 1] - UNION_CONTIG_EFF[same_slot_depth]
    } else if same_slot_depth == 6 {
        UNION_TAIL_SAME_SLOT_EFF
    } else {
        // Smooth sublinear continuation past the six-row table: strictly
        // decreasing depth keeps the marginal row price monotone.
        UNION_TAIL_SAME_SLOT_EFF * 0.98_f64.powi((same_slot_depth - 6) as i32)
    }
}

fn delta_u_at_eff(cur_eff: f64, same_slot_depth: usize) -> f64 {
    if !cur_eff.is_finite() || cur_eff <= 0.0 { return UNION_TOP_K as f64; }
    let w = eff_weight_for_depth(same_slot_depth);
    (expected_unique_experts(cur_eff + w) - expected_unique_experts(cur_eff)).max(0.0)
}

/// Marginal unique-expert occupancy `delta_U(M_cur, depth)`: `M_cur` verify
/// rows already in the lane batch (anchors + fixed + drafts), `depth` the
/// candidate's draft depth in its request (1 for the first draft row).
fn expert_delta_u(m_cur: usize, same_slot_depth: usize) -> f64 {
    if m_cur == 0 { return UNION_TOP_K as f64; }
    let d = same_slot_depth;
    // Pure single-slot C1 contiguous chain: reproduce U_contig(1..6) exactly.
    if d > 0 && d <= 5 && m_cur == d {
        return UNION_CONTIG_U[d + 1] - UNION_CONTIG_U[d];
    }
    let cur_eff = if d == 0 {
        1.0 + (m_cur - 1) as f64 * UNION_OTHER_ROW_AVG_EFF
    } else {
        let own_rows = m_cur.min(d);
        let other_rows = m_cur - own_rows;
        contig_eff_rows(own_rows) + other_rows as f64 * UNION_OTHER_ROW_AVG_EFF
    };
    delta_u_at_eff(cur_eff, d)
}

/// Confidence-head verify-row pricing. A draft row pays for itself when its
/// expected accepted tokens (`landing` survival) beat the measured price of
/// its added Spark expert-union bytes times the round's current yield.
#[derive(Clone, Copy, Debug, PartialEq)]
struct VerifyPricing {
    enabled: bool,
    /// Marginal round ms of one extra verify row at `VERIFY_PRICE_REF_ROWS`.
    row_ms: f64,
    /// Batch-sharing exponent in [0, 1] (share model): a row added to a batch
    /// of `r` verify rows costs `row_ms * (REF_ROWS / max(r, REF_ROWS))^share`.
    share: f64,
    /// Minimum calibrated per-position confidence probability for a row; the
    /// request's prefix stops at the first position below it.
    conf_gate: f64,
    /// `DRAFT_UNION_PRICING=on`: causal fixed + expert-union row price.
    union_pricing: bool,
    /// Non-MoE per-row cost in ms for the union model (`DRAFT_ROW_FIXED_MS`).
    row_fixed_ms: f64,
}

impl Default for VerifyPricing {
    fn default() -> Self {
        Self { enabled: false, row_ms: 2.0, share: 0.5, conf_gate: 0.1,
            union_pricing: false, row_fixed_ms: 0.5 }
    }
}

impl VerifyPricing {
    fn effective_row_ms(&self) -> f64 {
        if self.row_ms.is_finite() && self.row_ms > 0.0 { self.row_ms } else { 2.0 }
    }
    fn effective_share(&self) -> f64 {
        if self.share.is_finite() { self.share.clamp(0.0, 1.0) } else { 0.5 }
    }
    fn effective_conf_gate(&self) -> f64 {
        if self.conf_gate.is_finite() { self.conf_gate.clamp(0.0, 1.0) } else { 0.1 }
    }
    /// Sanitized non-MoE row cost: finite, in [0, 10] ms, strictly below the
    /// anchor so the expert component stays positive.
    fn effective_fixed_ms(&self) -> f64 {
        let row_ms = self.effective_row_ms();
        let fixed = if self.row_fixed_ms.is_finite() {
            self.row_fixed_ms.clamp(0.0, 10.0)
        } else { 0.5 };
        if fixed >= row_ms { (row_ms * 0.5).min(10.0) } else { fixed }
    }
    /// Marginal ms of adding one row to a batch with `m_cur` rows at draft
    /// `depth`. With union pricing off this is the power-law share model; with
    /// it on, fixed + calibrated expert-union cost anchored at
    /// `(VERIFY_PRICE_REF_ROWS, depth 1) == row_ms`.
    fn marginal_ms_at(&self, m_cur: usize, depth: usize) -> f64 {
        if self.union_pricing {
            let row_ms = self.effective_row_ms();
            let fixed = self.effective_fixed_ms();
            let reference = expert_delta_u(VERIFY_PRICE_REF_ROWS, 1);
            let expert_ms = if reference > 0.0 { (row_ms - fixed) / reference } else { 0.0 };
            // A row in a concurrent batch can never cost more than the flat
            // single-row anchor; union occupancy only discounts further.
            let price = (fixed + expert_ms * expert_delta_u(m_cur, depth.max(0))).min(row_ms);
            if price.is_finite() && price > 0.0 { price } else { fixed.max(f64::MIN_POSITIVE) }
        } else {
            let rows = m_cur.max(VERIFY_PRICE_REF_ROWS) as f64;
            let row_ms = if self.row_ms.is_finite() { self.row_ms.max(0.0) } else { 2.0 };
            row_ms * (VERIFY_PRICE_REF_ROWS as f64 / rows).powf(self.effective_share())
        }
    }

    /// Legacy single-argument marginal price (depth 1 under union pricing).
    fn marginal_ms(&self, rows_before: usize) -> f64 {
        self.marginal_ms_at(rows_before, 1)
    }

    /// Total row-dependent ms of a batch with `rows` verify rows (anchors
    /// included), anchored so a C1 reference batch pays [`self.row_ms`] a row.
    fn rows_ms(&self, rows: usize) -> f64 {
        (0..rows).map(|r| self.marginal_ms_at(r, 1)).sum()
    }
}

/// The policy and all of its state: one per serving process.
#[derive(Clone, Debug)]
pub struct DraftHistory {
    spec: DrafterSpec,
    control: DraftControl,
    server: [Vec<Window>; 2],
    platt: Vec<Platt>,
    requests: HashMap<u64, Request>,
    stats: DraftHistoryStats,
    rule: CutRule,
    cost: RoundCost,
    pricing: VerifyPricing,
    /// Exponentially decayed non-row round ms per context band, from
    /// `observe_cost`; NaN until the band has one observed round.
    base_ms: [f64; 4],
    round_context: usize,
    /// The neural keep cut of the round being planned.
    round_cut: f64,
    calibration_round: u64,
    last_judged: Vec<[u64; SCORE_BINS]>,
    /// Recent union-allocator charged row costs: (band, rows, cost_ms).
    /// `observe_cost` subtracts the charged cost rather than the depth-1
    /// canonical total so the learned non-row base matches the allocator.
    planned_union_costs: VecDeque<(usize, usize, f64)>,
}

impl DraftHistory {
    pub fn new(spec: DrafterSpec, control: DraftControl) -> Self {
        let control = match control {
            DraftControl::Fixed(n) => DraftControl::Fixed(n.min(spec.block)),
            other => other,
        };
        Self {
            spec, control,
            server: [vec![Window::new(); spec.block], vec![Window::new(); spec.copy]],
            platt: if spec.head.scored() { vec![Platt::new(); spec.block] } else { Vec::new() },
            requests: HashMap::new(),
            rule: CutRule::Fixed, cost: RoundCost::default(),
            pricing: VerifyPricing::default(), base_ms: [f64::NAN; 4], round_context: 0,
            round_cut: KEEP_CUT,
            calibration_round: 0,
            last_judged: if control == DraftControl::History && spec.head.scored() {
                vec![[0; SCORE_BINS]; spec.block]
            } else { Vec::new() },
            planned_union_costs: VecDeque::new(),
            stats: DraftHistoryStats {
                length_histogram: vec![0; spec.block + spec.copy + 1],
                position_reached: vec![0; spec.block], position_accepted: vec![0; spec.block],
                copy_reached: vec![0; spec.copy], copy_accepted: vec![0; spec.copy],
                ..Default::default()
            },
        }
    }

    pub fn spec(&self) -> DrafterSpec { self.spec }

    /// `DRAFT_POLICY=clamped`: the per-round cut follows the online round cost.
    pub fn with_cut_rule(mut self, rule: CutRule) -> Self { self.rule = rule; self }
    pub fn cut_rule(&self) -> CutRule { self.rule }

    /// Opt-in verify-row pricing (`DRAFT_VERIFY_PRICING`): choose each
    /// request's verified prefix from the calibrated confidence head by
    /// expected accepted tokens against the batch-dependent row price.
    pub fn with_verify_pricing(mut self, enabled: bool, row_ms: f64, share: f64, conf_gate: f64) -> Self {
        let (union_pricing, row_fixed_ms) = (self.pricing.union_pricing, self.pricing.row_fixed_ms);
        self.pricing = VerifyPricing {
            enabled,
            row_ms: if row_ms.is_finite() && row_ms > 0.0 { row_ms } else { 2.0 },
            share: if share.is_finite() { share.clamp(0.0, 1.0) } else { 0.5 },
            conf_gate: if conf_gate.is_finite() { conf_gate.clamp(0.0, 1.0) } else { 0.1 },
            union_pricing,
            row_fixed_ms,
        };
        self
    }
    /// Opt-in union-aware verify-row pricing (`DRAFT_UNION_PRICING=on` +
    /// `DRAFT_ROW_FIXED_MS`). Requires verify-row pricing to be enabled.
    pub fn with_union_pricing(mut self, enabled: bool, row_fixed_ms: f64) -> Self {
        self.pricing.union_pricing = enabled && self.pricing.enabled;
        self.pricing.row_fixed_ms = row_fixed_ms;
        self
    }
    /// Whether this policy is scored `history` with verify-row pricing.
    pub fn verify_pricing_active(&self) -> bool {
        self.pricing.enabled && self.control == DraftControl::History && self.spec.head.scored()
    }
    /// Whether the active verify-row pricing uses the fixed + expert-union model.
    pub fn verify_union_pricing_active(&self) -> bool {
        self.verify_pricing_active() && self.pricing.union_pricing
    }
    /// Configure copy candidates that may follow `id`'s neural prefix in the
    /// next union-priced allocation. `probabilities` are conditional per-row
    /// acceptance probabilities; empty uses the policy's copy history track.
    /// `window_len` is the copy tokens available from the copy start and
    /// `max_rows` the request's total neural+copy draft cap (`usize::MAX` none).
    pub fn set_copy_plan(&mut self, id: u64, min_neural: usize, max_neural: usize,
        window_len: usize, max_rows: usize, probabilities: &[f64]) {
        if let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) {
            pending.copy_plan = Some(CopyPlan {
                min_neural, max_neural, window_len, max_rows,
                probabilities: probabilities.to_vec(),
            });
        }
    }
    /// Drop any preplanned copy rows for `id` this round.
    pub fn clear_copy_plan(&mut self, id: u64) {
        if let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) {
            pending.copy_plan = None;
        }
    }

    /// The neural keep cut the last planned round used.
    pub fn round_cut(&self) -> f64 { self.round_cut }

    /// Feed one measured round to the online cost (`clamped` reads it; verify
    /// pricing learns its non-row base from the same round).
    pub fn observe_cost(&mut self, context: usize, rows: usize, seconds: f64) {
        self.cost.observe(context, rows, seconds);
        if !self.pricing.enabled { return; }
        let band = band_of(context);
        let charged = if self.pricing.union_pricing {
            let matched = self.planned_union_costs.iter()
                .position(|&(b, r, _)| b == band && r == rows);
            match matched {
                Some(index) => self.planned_union_costs.remove(index).map(|(_, _, cost)| cost),
                None => None,
            }
        } else { None };
        let row_cost = charged.unwrap_or_else(|| self.pricing.rows_ms(rows));
        if rows > 0 && seconds.is_finite() && seconds > 0.0 {
            let sample = seconds * 1000.0 - row_cost;
            let base = &mut self.base_ms[band];
            *base = if base.is_finite() { 0.9 * *base + 0.1 * sample } else { sample };
        }
    }

    /// The fitted round-cost line `(intercept, seconds_per_row)` for a context
    /// band once warm, or `None` before the online fit has enough evidence.
    pub fn cost_line(&self, context: usize) -> Option<(f64, f64)> { self.cost.line(context) }

    /// Set the round's cut before planning it: `context` is its requests' mean
    /// committed context.
    pub fn begin_round(&mut self, context: usize, requests: usize) {
        self.round_context = context;
        self.round_cut = match self.rule {
            CutRule::Fixed => KEEP_CUT,
            CutRule::Clamped => self.cost.cut(context, requests),
        };
    }
    pub fn control(&self) -> DraftControl { self.control }
    pub fn stats(&self) -> &DraftHistoryStats { &self.stats }

    /// The most positions any request can verify in one round.
    pub fn max_positions(&self) -> usize {
        match self.control {
            DraftControl::History => self.spec.block + self.spec.copy,
            DraftControl::Fixed(n) => n,
            DraftControl::Off => 0,
        }
    }

    fn cold(track: usize) -> f64 { if track == NEURAL { NEURAL_COLD_RATE } else { COPY_COLD_RATE } }

    fn position(&self, request: &Request, track: usize, position: usize) -> Planned {
        let (accepted, reached) = request.counts(track, position);
        let window = &self.server[track][position];
        let server = window.rate(Self::cold(track));
        let prior = request.prior_strength();
        let denominator = f64::from(reached) + prior;
        // Unknown after the fade: stop here and explore this position.
        let p = if denominator == 0. { 0. } else { (f64::from(accepted) + prior * server) / denominator };
        Planned { p, score: None, calibrated: None,
            accepted, reached, server, server_reached: window.len as u32 }
    }

    /// The history estimate for `id` at a neural position now.
    pub fn probability(&self, id: u64, position: usize) -> f64 {
        static NEW: std::sync::OnceLock<Request> = std::sync::OnceLock::new();
        let request = self.requests.get(&id).unwrap_or_else(|| NEW.get_or_init(Request::default));
        self.position(request, NEURAL, position).p
    }

    /// Positions of a track to verify: the leading kept ones plus one explore.
    /// A neural track keeps while the product of its history estimates stays
    /// above the cut; a copy track while each position's own estimate does.
    fn track_plan(&self, request: &Request, track: usize, limit: usize) -> (Vec<Planned>, usize) {
        let mut planned = Vec::with_capacity(limit.min(8));
        let (mut keep, mut product) = (0, 1.);
        for position in 0..limit {
            let entry = self.position(request, track, position);
            planned.push(entry);
            product = if track == NEURAL { product * entry.p } else { entry.p };
            let cut = if track == NEURAL { self.round_cut } else { KEEP_CUT };
            if product > cut { keep += 1; } else { break; }
        }
        (planned, keep)
    }

    /// Plan each request's neural draft before the draft pass. `requests` are
    /// (identity, room): the most drafts the request may verify this round.
    /// `max_rows` is the round's verify-row budget, anchors included. Returns
    /// the drafts to ask the drafter for, in request order. With per-token
    /// scores the verify budget is applied only after the draft pass.
    pub fn plan(&mut self, requests: &[(u64, usize)], max_rows: usize) -> Vec<usize> {
        let scored = self.control == DraftControl::History && self.spec.head.scored();
        let mut depths = Vec::with_capacity(requests.len());
        for &(id, room) in requests {
            let cold;
            let request = match self.requests.get(&id) {
                Some(request) => request,
                None => {
                    cold = Request::default();
                    &cold
                }
            };
            let limit = room.min(self.spec.block);
            let (planned, keep) = match self.control {
                DraftControl::Off => (Vec::new(), 0),
                DraftControl::History if scored => {
                    ((0..limit).map(|position| self.position(request, NEURAL, position)).collect(), 0)
                }
                DraftControl::History => self.track_plan(request, NEURAL, limit),
                DraftControl::Fixed(n) => {
                    let n = n.min(limit);
                    ((0..n).map(|position| self.position(request, NEURAL, position)).collect(), n)
                }
            };
            let granted = planned.len();
            depths.push(granted);
            let pending = Pending { room, keep, planned: [planned, Vec::new()],
                granted: [granted, 0], ..Default::default() };
            self.requests.entry(id).or_default().pending = Some(pending);
        }
        // A round has one anchor per request. Without scores, settle only
        // when the plans compete for rows; otherwise every grant stands.
        if scored || depths.iter().sum::<usize>() <= max_rows.saturating_sub(requests.len()) {
            return depths;
        }
        let ids: Vec<u64> = requests.iter().map(|&(id, _)| id).collect();
        self.settle(&ids, max_rows)
    }

    /// Cut the proposal to its keep prefix (calibrated product above the cut)
    /// and one explore. Token-only drafters keep their history-based plan.
    pub fn refine(&mut self, id: u64, drafted: usize, scores: Option<&[f32]>) -> usize {
        let pricing = self.verify_pricing_active();
        let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) else { return 0 };
        let planned = &mut pending.planned[NEURAL];
        planned.truncate(drafted);
        if self.spec.head.scored() {
            let scores = scores.unwrap_or_default();
            pending.head = scores[..scores.len().min(planned.len())].to_vec();
            for (position, (entry, &score)) in planned.iter_mut().zip(scores).enumerate() {
                if !score.is_finite() { continue; }
                let calibrated = self.platt[position].apply(logit(self.spec.head, score));
                entry.calibrated = Some(calibrated);
                entry.score = Some(calibrated);
            }
            if self.control == DraftControl::History {
                if pricing {
                    // Keep every calibrated position for the batch allocation
                    // in `allocate_priced`.
                    pending.keep = planned.len();
                } else {
                    let (mut product, cut) = (1., self.round_cut);
                    pending.keep = planned.iter().take_while(|entry| {
                        product *= entry.score.unwrap_or(0.);
                        product > cut
                    }).count();
                    planned.truncate(pending.keep + 1);
                }
            }
        }
        pending.granted[NEURAL] = planned.len();
        pending.granted[NEURAL]
    }

    /// Allocate each request's verified neural prefix for the round under row
    /// pricing: candidate row `j` of request `i` has expected accepted token
    /// gain equal to its landing survival `prod_{t<=j} p_t` (calibrated
    /// confidence head), and a batch of `R` verify rows costs
    /// [`VerifyPricing::rows_ms`]. Chooses the total row count maximizing
    /// expected tokens / (non-row base + row cost), respecting the
    /// prefix-per-request order and the `max_rows` budget. Returns each
    /// request's neural drafts in `ids` order and updates its pending plan.
    pub fn allocate_priced(&mut self, ids: &[u64], max_rows: usize, fixed_rows: usize) -> Vec<usize> {
        if !self.verify_pricing_active() {
            return ids.iter().map(|id| self.requests.get(id)
                .and_then(|request| request.pending.as_ref())
                .map_or(0, |pending| pending.granted[NEURAL])).collect();
        }
        if self.pricing.union_pricing {
            return self.allocate_priced_union(ids, max_rows, fixed_rows)
                .into_iter().map(|(neural, _)| neural).collect();
        }
        self.allocate_priced_share(ids, max_rows, fixed_rows)
    }

    /// Existing power-law share allocation (`DRAFT_UNION_PRICING=off`): kept
    /// byte-for-byte equivalent to the pre-union priced path.
    fn allocate_priced_share(&mut self, ids: &[u64], max_rows: usize, fixed_rows: usize) -> Vec<usize> {
        let pricing = self.pricing;
        let band = band_of(self.round_context);
        let base = if self.base_ms[band].is_finite() {
            self.base_ms[band].max(0.0)
        } else {
            self.cost.line(self.round_context)
                .map_or(0.0, |(intercept, _)| (intercept * 1000.0).max(0.0))
        };
        let budget = max_rows.saturating_sub(ids.len().saturating_add(fixed_rows));
        let mut gains: Vec<Vec<f64>> = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut per = Vec::new();
            if let Some(pending) = self.requests.get(&id).and_then(|request| request.pending.as_ref()) {
                let mut landing = 1.0;
                for entry in &pending.planned[NEURAL] {
                    let raw = entry.score.unwrap_or(0.0);
                    if !raw.is_finite() { break; }
                    let p = raw.clamp(0.0, 1.0);
                    if p < pricing.conf_gate || p <= 0.0 { break; }
                    landing *= p;
                    if !(landing > 0.0 && landing.is_finite()) { break; }
                    per.push(landing);
                }
            }
            gains.push(per);
        }
        let anchors = ids.len();
        let mut cursor = vec![0usize; ids.len()];
        let mut counts = vec![0usize; ids.len()];
        let mut expected = anchors as f64;
        let mut best_counts = counts.clone();
        let mut best_rate = expected / (base + pricing.rows_ms(anchors + fixed_rows)).max(1e-9);
        let limit = gains.iter().map(Vec::len).sum::<usize>().min(budget);
        for _ in 0..limit {
            let mut next: Option<(usize, f64)> = None;
            for (i, per) in gains.iter().enumerate() {
                if cursor[i] >= per.len() { continue; }
                let gain = per[cursor[i]];
                let better = next.is_none_or(|(best_i, best_gain)| {
                    gain > best_gain || (gain == best_gain && i < best_i)
                });
                if better { next = Some((i, gain)); }
            }
            let Some((i, gain)) = next else { break; };
            cursor[i] += 1;
            counts[i] += 1;
            expected += gain;
            let rows = anchors + fixed_rows + counts.iter().sum::<usize>();
            let rate = expected / (base + pricing.rows_ms(rows)).max(1e-9);
            if rate > best_rate {
                best_rate = rate;
                best_counts = counts.clone();
            }
        }
        for (i, &id) in ids.iter().enumerate() {
            let alloc = best_counts[i];
            if let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) {
                let alloc = alloc.min(pending.planned[NEURAL].len());
                pending.granted[NEURAL] = alloc;
                pending.planned[NEURAL].truncate(alloc);
                pending.granted[COPY] = 0;
                pending.planned[COPY].clear();
                pending.keep = alloc;
                best_counts[i] = alloc;
            }
        }
        best_counts
    }

    /// Joint neural + copy frontier allocation under the fixed + expert-union
    /// row price (`DRAFT_UNION_PRICING=on`). Every candidate row's value is its
    /// survival gain divided by the marginal ms of adding it to the lane batch
    /// at its draft depth; prefix order is mandatory, copy rows are priced
    /// from their reaching survival, and the best batch rate along the chosen
    /// sequence is retained. Returns `(neural, copy)` drafts per request in
    /// `ids` order and updates each pending plan.
    pub fn allocate_priced_union(&mut self, ids: &[u64], max_rows: usize, fixed_rows: usize) -> Vec<(usize, usize)> {
        if !self.verify_pricing_active() {
            return ids.iter().map(|id| self.requests.get(id)
                .and_then(|request| request.pending.as_ref())
                .map_or((0, 0), |pending| (pending.granted[NEURAL], pending.granted[COPY]))).collect();
        }
        if !self.pricing.union_pricing {
            let neural = self.allocate_priced_share(ids, max_rows, fixed_rows);
            return neural.into_iter().map(|n| (n, 0)).collect();
        }
        let pricing = self.pricing;
        let gate = pricing.effective_conf_gate();
        let band = band_of(self.round_context);
        let base = if self.base_ms[band].is_finite() {
            self.base_ms[band].max(0.0)
        } else {
            self.cost.line(self.round_context)
                .map_or(0.0, |(intercept, _)| (intercept * 1000.0).max(0.0))
        };
        let budget = max_rows.saturating_sub(ids.len().saturating_add(fixed_rows));
        let mut neural_landings: Vec<Vec<f64>> = Vec::with_capacity(ids.len());
        let mut copy_landings: Vec<Vec<f64>> = Vec::with_capacity(ids.len());
        let mut plans: Vec<Option<CopyPlan>> = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut neural = vec![1.0];
            let mut copy = vec![1.0];
            let mut window = None;
            if let Some(request) = self.requests.get(&id) {
                if let Some(pending) = request.pending.as_ref() {
                    let mut landing = 1.0;
                    for entry in &pending.planned[NEURAL] {
                        let raw = entry.score.unwrap_or(0.0);
                        if !raw.is_finite() { break; }
                        let p = raw.clamp(0.0, 1.0);
                        if p < gate || p <= 0.0 { break; }
                        landing *= p;
                        if !(landing > 0.0 && landing.is_finite()) { break; }
                        neural.push(landing);
                    }
                    if let Some(plan) = pending.copy_plan.as_ref() {
                        let max_copy = if plan.probabilities.is_empty() {
                            self.spec.copy.min(plan.window_len)
                        } else {
                            plan.probabilities.len().min(plan.window_len).min(self.spec.copy)
                        };
                        let mut probabilities = Vec::with_capacity(max_copy);
                        if plan.probabilities.is_empty() {
                            for position in 0..max_copy {
                                probabilities.push(self.position(request, COPY, position).p);
                            }
                        } else {
                            probabilities.extend_from_slice(&plan.probabilities[..max_copy]);
                        }
                        let mut landing = 1.0;
                        for raw in probabilities {
                            if !raw.is_finite() { break; }
                            let p = raw.clamp(0.0, 1.0);
                            if p < gate || p <= 0.0 { break; }
                            landing *= p;
                            if !(landing > 0.0 && landing.is_finite()) { break; }
                            copy.push(landing);
                        }
                        if copy.len() > 1 && plan.min_neural <= plan.max_neural
                            && plan.min_neural < plan.window_len {
                            window = Some(CopyPlan {
                                min_neural: plan.min_neural,
                                max_neural: plan.max_neural,
                                window_len: plan.window_len,
                                max_rows: plan.max_rows,
                                probabilities: Vec::new(),
                            });
                        }
                    }
                }
            }
            neural_landings.push(neural);
            copy_landings.push(copy);
            plans.push(window);
        }
        let anchors = ids.len();
        let initial_rows = anchors.saturating_add(fixed_rows);
        let initial_cost = pricing.rows_ms(initial_rows);
        let mut expected = anchors as f64;
        let mut cost = initial_cost;
        let mut m_cur = initial_rows;
        let mut neural_counts = vec![0usize; ids.len()];
        let mut copy_counts = vec![0usize; ids.len()];
        let mut best_neural = neural_counts.clone();
        let mut best_copy = copy_counts.clone();
        let mut best_cost = cost;
        let mut best_rate = expected / (base + cost).max(1e-9);
        for _ in 0..budget {
            let best = {
                let mut best: Option<(usize, bool, f64, f64)> = None;
                let mut consider = |i: usize, is_copy: bool, gain: f64, marginal: f64| {
                    if !(gain.is_finite() && marginal.is_finite() && marginal > 0.0) { return; }
                    let value = gain / marginal;
                    let better = match best {
                        None => true,
                        Some((best_i, _, _, best_value)) =>
                            value > best_value || (value == best_value && i < best_i),
                    };
                    if better { best = Some((i, is_copy, gain, marginal)); }
                };
                for i in 0..ids.len() {
                    let d = neural_counts[i];
                    let c = copy_counts[i];
                    let cap = plans[i].as_ref().map_or(usize::MAX, |plan| plan.max_rows);
                    let neural_next = c == 0 && d < cap && d + 1 < neural_landings[i].len();
                    if neural_next {
                        let depth = d + 1;
                        consider(i, false, neural_landings[i][d + 1],
                            pricing.marginal_ms_at(m_cur, depth));
                        // Copy rows extend a finished neural prefix; never let
                        // a copy row preempt the request's remaining neural
                        // draft rows (and strand them).
                        continue;
                    }
                    if let Some(plan) = plans[i].as_ref() {
                        if d >= plan.min_neural && d <= plan.max_neural {
                            let available = (copy_landings[i].len() - 1)
                                .min(plan.window_len.saturating_sub(d))
                                .min(plan.max_rows.saturating_sub(d));
                            let next = c + 1;
                            if next <= available {
                                let gain = neural_landings[i][d] * copy_landings[i][next];
                                let depth = d + next;
                                consider(i, true, gain, pricing.marginal_ms_at(m_cur, depth));
                            }
                        }
                    }
                }
                best
            };
            let Some((i, is_copy, gain, marginal)) = best else { break; };
            if is_copy { copy_counts[i] += 1; } else { neural_counts[i] += 1; }
            expected += gain;
            cost += marginal;
            m_cur += 1;
            let rate = expected / (base + cost).max(1e-9);
            if rate > best_rate {
                best_rate = rate;
                best_neural = neural_counts.clone();
                best_copy = copy_counts.clone();
                best_cost = cost;
            }
        }
        let mut results = Vec::with_capacity(ids.len());
        for (i, &id) in ids.iter().enumerate() {
            let mut neural = best_neural[i];
            let mut copy = best_copy[i];
            let copy_planned: Vec<Planned> = if copy > 0 {
                let fallback = Request::default();
                let request = self.requests.get(&id).unwrap_or(&fallback);
                (0..copy).map(|position| self.position(request, COPY, position)).collect()
            } else { Vec::new() };
            if let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) {
                neural = neural.min(pending.planned[NEURAL].len());
                copy = copy.min(copy_planned.len());
                pending.granted[NEURAL] = neural;
                pending.planned[NEURAL].truncate(neural);
                pending.granted[COPY] = copy;
                pending.planned[COPY] = copy_planned;
                pending.planned[COPY].truncate(copy);
                pending.keep = neural;
                pending.copy_plan = None;
                results.push((neural, copy));
            } else {
                results.push((0, 0));
            }
        }
        let actual_rows = initial_rows + results.iter().map(|&(neural, copy)| neural + copy).sum::<usize>();
        if self.planned_union_costs.len() == 16 { self.planned_union_costs.pop_front(); }
        self.planned_union_costs.push_back((band, actual_rows, best_cost));
        results
    }

    /// Fit copy rows into the remaining row budget after priced neural rows,
    /// preserving each neural allocation (and every copy prefix's order).
    /// Returns each request's neural plus copy drafts.
    pub fn settle_copy(&mut self, ids: &[u64], max_rows: usize) -> Vec<usize> {
        let neural: Vec<usize> = ids.iter().map(|id| self.requests.get(id)
            .and_then(|request| request.pending.as_ref())
            .map_or(0, |pending| pending.granted[NEURAL])).collect();
        let wanted: Vec<usize> = ids.iter().map(|id| self.requests.get(id)
            .and_then(|request| request.pending.as_ref())
            .map_or(0, |pending| pending.granted[COPY])).collect();
        let total: usize = wanted.iter().sum();
        let fixed = ids.len() + neural.iter().sum::<usize>();
        let budget = max_rows.saturating_sub(fixed);
        let mut granted = wanted.clone();
        if total > budget {
            let probs: Vec<Vec<f64>> = ids.iter().map(|id| self.requests.get(id)
                .and_then(|request| request.pending.as_ref())
                .map_or_else(Vec::<f64>::new, |pending| pending.planned[COPY].iter().map(|entry| entry.p).collect())).collect();
            granted = vec![0; ids.len()];
            for _ in 0..budget {
                let next = (0..ids.len()).filter(|&i| granted[i] < wanted[i])
                    .max_by(|&a, &b| {
                        let pa = probs[a].get(granted[a]).copied().unwrap_or(0.0);
                        let pb = probs[b].get(granted[b]).copied().unwrap_or(0.0);
                        pa.total_cmp(&pb)
                            .then_with(|| granted[b].cmp(&granted[a]))
                            .then_with(|| ids[b].cmp(&ids[a]))
                    });
                let Some(next) = next else { break; };
                granted[next] += 1;
            }
            self.stats.budget_cut += (total - granted.iter().sum::<usize>()) as u64;
        }
        for (i, &id) in ids.iter().enumerate() {
            if let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) {
                pending.granted[COPY] = granted[i].min(pending.planned[COPY].len());
                pending.planned[COPY].truncate(pending.granted[COPY]);
                granted[i] = pending.granted[COPY];
            }
        }
        ids.iter().enumerate().map(|(i, _)| neural[i] + granted[i]).collect()
    }

    /// Clear a request's plan before the shared budget fit: used when an
    /// external prediction proposal replaces its dSpark drafts this round, so
    /// the history tracks neither reserve rows nor learn from prediction rows.
    pub fn suppress(&mut self, id: u64) {
        if let Some(request) = self.requests.get_mut(&id) {
            request.pending = Some(Pending::default());
        }
    }

    /// A history copy agrees with every neural position still planned for `id`
    /// and offers `available` more tokens. Returns how many of them to verify.
    pub fn extend_copy(&mut self, id: u64, available: usize) -> usize {
        if self.control != DraftControl::History { return 0; }
        let Some(mut request) = self.requests.remove(&id) else { return 0 };
        let mut count = 0;
        if let Some(room) = request.pending.as_ref().map(|pending| pending.room.saturating_sub(pending.granted[NEURAL])) {
            let (planned, _) = self.track_plan(&request, COPY, available.min(self.spec.copy).min(room));
            count = planned.len();
            let pending = request.pending.as_mut().expect("checked above");
            pending.granted[COPY] = count;
            pending.planned[COPY] = planned;
        }
        self.requests.insert(id, request);
        count
    }

    /// Settle kept drafts, then add one scored stop if the verifier has room.
    /// Prefer the least recently judged position/score bins;
    /// among equally stale bins, prefer stops closest to the keep cut.
    pub fn settle_with_padding(&mut self, ids: &[u64], max_rows: usize,
        bucket: impl Fn(usize) -> Option<usize>) -> Vec<usize> {
        if self.control != DraftControl::History || self.last_judged.is_empty() {
            return self.settle(ids, max_rows);
        }
        let mut stops = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) else { continue };
            let k = pending.keep;
            if pending.granted[NEURAL] <= k { continue; }
            if let Some(&raw) = pending.head.get(k).filter(|score| score.is_finite()) {
                let bin = score_bin(self.spec.head, raw);
                let joint = pending.planned[NEURAL][..=k].iter().map(|p| p.score.unwrap_or(0.)).product::<f64>();
                stops.push((i, pending.planned[NEURAL][k], self.last_judged[k][bin], (joint - self.round_cut).abs(),
                    std::mem::take(&mut pending.planned[COPY])));
            }
            pending.granted = [k, 0];
            pending.planned[NEURAL].truncate(k);
            // A copy suffix had agreed with the original neural proposal.
            pending.planned[COPY].clear();
        }
        let mut granted = self.settle(ids, max_rows);
        let rows = ids.len() + granted.iter().sum::<usize>();
        if rows >= max_rows || stops.is_empty() { return granted; }
        // The smallest verify shapes are bandwidth-bound; only protect
        // crossings into larger buckets, where the padding becomes expensive.
        if let (Some(before), Some(after)) = (bucket(rows), bucket(rows + 1)) {
            if after > 8 && after > before { return granted; }
        }
        let best = stops.into_iter().filter(|(i, _, _, _, _)| {
            let p = self.requests[&ids[*i]].pending.as_ref().expect("excluded stop");
            p.granted[NEURAL] == p.keep
        }).min_by(|(i, _, a, da, _), (j, _, b, db, _)| a.cmp(b).then_with(|| da.total_cmp(db))
            .then_with(|| ids[*i].cmp(&ids[*j])));
        if let Some((i, stop, _, _, mut copy)) = best {
            // The chosen stop still supports its agreeing copy. Keep only
            // what fits after the kept drafts and within the admitted shape.
            let limit = bucket(rows + 1).map_or(max_rows, |shape| shape.min(max_rows));
            copy.truncate(limit - (rows + 1));
            let p = self.requests.get_mut(&ids[i]).and_then(|r| r.pending.as_mut()).expect("eligible stop");
            p.planned[NEURAL].push(stop);
            p.granted[NEURAL] += 1;
            p.granted[COPY] = copy.len();
            granted[i] += 1 + copy.len();
            p.planned[COPY] = copy;
        }
        granted
    }

    /// Fit the round into `max_rows` verify rows (one anchor per request plus
    /// its drafts): positions are granted across requests by probability,
    /// highest first, each request keeping a prefix of its plan; equal
    /// probabilities go to the request with fewer drafts so far, then to the
    /// older one. Returns each request's drafts.
    pub fn settle(&mut self, ids: &[u64], max_rows: usize) -> Vec<usize> {
        let wanted: Vec<[usize; 2]> = ids.iter().map(|id| self.requests.get(id)
            .and_then(|request| request.pending.as_ref()).map_or([0, 0], |pending| pending.granted)).collect();
        let total: usize = wanted.iter().map(|w| w[0] + w[1]).sum();
        let budget = max_rows.saturating_sub(ids.len());
        if total <= budget { return wanted.iter().map(|w| w[0] + w[1]).collect(); }
        let probability = |index: usize, taken: usize| {
            let pending = self.requests[&ids[index]].pending.as_ref().expect("wanted positions have a plan");
            if taken < wanted[index][NEURAL] {
                let entry = &pending.planned[NEURAL][taken];
                if self.control == DraftControl::History && self.spec.head.scored() {
                    entry.score.unwrap_or(0.)
                } else { entry.p }
            } else { pending.planned[COPY][taken - wanted[index][NEURAL]].p }
        };
        let mut granted = vec![0usize; ids.len()];
        for _ in 0..budget {
            let next = (0..ids.len()).filter(|&i| granted[i] < wanted[i][0] + wanted[i][1])
                .max_by(|&a, &b| probability(a, granted[a]).total_cmp(&probability(b, granted[b]))
                    .then_with(|| granted[b].cmp(&granted[a])).then_with(|| ids[b].cmp(&ids[a])));
            let Some(next) = next else { break };
            granted[next] += 1;
        }
        self.stats.budget_cut += (total - granted.iter().sum::<usize>()) as u64;
        for ((id, &granted), wanted) in ids.iter().zip(&granted).zip(&wanted) {
            let Some(pending) = self.requests.get_mut(id).and_then(|request| request.pending.as_mut())
                else { continue; };
            pending.granted = [granted.min(wanted[NEURAL]), granted.saturating_sub(wanted[NEURAL])];
            pending.planned[NEURAL].truncate(pending.granted[NEURAL]);
            pending.planned[COPY].truncate(pending.granted[COPY]);
        }
        granted
    }

    /// Learn from one verified round. With `trace`, also return what every
    /// planned position looked like and what became of it.
    pub fn observe(&mut self, outcomes: &[DraftOutcome], trace: bool) -> Option<RoundTrace> {
        if !self.last_judged.is_empty() { self.calibration_round += 1; }
        let mut requests = Vec::with_capacity(if trace { outcomes.len() } else { 0 });
        for outcome in outcomes {
            let mut request = self.requests.remove(&outcome.id).unwrap_or_default();
            // A round the policy did not plan (a caller's own fixed shape) is all neural.
            let pending = request.pending.take().unwrap_or_else(|| Pending {
                room: outcome.proposed, keep: outcome.proposed.min(self.spec.block),
                granted: [outcome.proposed.min(self.spec.block), 0], ..Default::default() });
            let proposed = outcome.proposed.min(pending.granted[NEURAL] + pending.granted[COPY]);
            let accepted = outcome.accepted.min(proposed);
            // The position after the accepted prefix was judged unless the round was censored.
            let judged = (accepted + usize::from(!outcome.censored)).min(proposed);
            let neural = proposed.min(pending.granted[NEURAL]);
            let reached = [judged.min(neural), judged.saturating_sub(neural)];
            let kept = [accepted.min(neural), accepted.saturating_sub(neural)];
            for track in [NEURAL, COPY] {
                for position in 0..reached[track] {
                    let hit = position < kept[track];
                    self.server[track][position].push(hit);
                    let (reached, accepted) = if track == NEURAL {
                        (&mut self.stats.position_reached, &mut self.stats.position_accepted)
                    } else { (&mut self.stats.copy_reached, &mut self.stats.copy_accepted) };
                    reached[position] += 1;
                    accepted[position] += u64::from(hit);
                    if track == NEURAL && self.spec.head.scored() {
                        if let Some(&score) = pending.head.get(position).filter(|score| score.is_finite()) {
                            self.platt[position].observe(logit(self.spec.head, score), hit);
                            if let Some(bins) = self.last_judged.get_mut(position) {
                                bins[score_bin(self.spec.head, score)] = self.calibration_round;
                            }
                        }
                    }
                }
            }
            let explores = self.control == DraftControl::History;
            if explores && reached[NEURAL] > pending.keep {
                self.stats.explored += 1;
                self.stats.explore_accepted += u64::from(kept[NEURAL] > pending.keep);
            }
            self.stats.rounds += 1;
            self.stats.verified_drafts += proposed as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.short_rounds += u64::from(proposed <= 1 && pending.room.min(self.spec.block) > 1);
            if let Some(bucket) = self.stats.length_histogram.get_mut(proposed) { *bucket += 1; }
            if request.rounds.len() == REQUEST_WINDOW { request.rounds.pop_front(); }
            request.completed_rounds = request.completed_rounds.saturating_add(1);
            request.rounds.push_back(Round { reached: reached.map(|n| n as u8), accepted: kept.map(|n| n as u8) });
            if trace {
                let mut positions = Vec::with_capacity(proposed);
                for (track, label) in [(NEURAL, Track::Neural), (COPY, Track::Copy)] {
                    for (position, planned) in pending.planned[track].iter().enumerate() {
                        let head = if track == NEURAL { pending.head.get(position).copied() } else { None };
                        positions.push(PositionTrace { track: label, position, p: planned.p, score: planned.score,
                            accepted: planned.accepted, reached: planned.reached, server: planned.server,
                            server_reached: planned.server_reached,
                            explore: explores && if track == NEURAL { position >= pending.keep }
                                else { position + 1 == pending.planned[COPY].len() && planned.p <= KEEP_CUT },
                            head, calibrated: planned.calibrated,
                            outcome: (position < reached[track]).then_some(position < kept[track]) });
                    }
                }
                requests.push(RequestTrace { id: outcome.id, request_id: None, room: pending.room, keep: pending.keep,
                    neural: pending.granted[NEURAL], copy: pending.granted[COPY],
                    proposed, accepted_drafts: accepted, censored: outcome.censored, positions });
            }
            self.requests.insert(outcome.id, request);
        }
        trace.then(|| RoundTrace { policy: self.control.label(), block: self.spec.block,
            rounds: self.stats.rounds, short_rounds: self.stats.short_rounds, short_share: self.stats.short_share(),
            explored: self.stats.explored, explore_accepted: self.stats.explore_accepted,
            requests })
    }

    /// Forget a finished request.
    pub fn release(&mut self, id: u64) { self.requests.remove(&id); }

    /// Server-wide state for `/v1/stats`.
    pub fn snapshot(&self) -> serde_json::Value {
        let track = |track: usize, reached: &[u64], accepted: &[u64]| -> Vec<serde_json::Value> {
            self.server[track].iter().enumerate().map(|(position, window)| serde_json::json!({
                "position": position + 1, "window_rate": window.rate(Self::cold(track)), "window_rounds": window.len,
                "reached": reached[position], "accepted": accepted[position],
                "calibration": (track == NEURAL && self.spec.head.scored())
                    .then(|| self.platt[position].theta),
            })).collect()
        };
        let mut snapshot = serde_json::json!({
            "policy": self.control.label(), "block": self.spec.block, "head": self.spec.head,
            "copy_positions": self.spec.copy, "request_window": REQUEST_WINDOW, "server_window": SERVER_WINDOW,
            "prior_strength": PRIOR_STRENGTH, "fade_rounds": FADE_ROUNDS, "active_requests": self.requests.len(),
            "rounds": self.stats.rounds, "verified_drafts": self.stats.verified_drafts,
            "accepted_drafts": self.stats.accepted_drafts, "short_rounds": self.stats.short_rounds,
            "short_share": self.stats.short_share(),
            "explored": self.stats.explored, "explore_accepted": self.stats.explore_accepted,
            "budget_cut": self.stats.budget_cut,
            "length_histogram": self.stats.length_histogram,
            "positions": track(NEURAL, &self.stats.position_reached, &self.stats.position_accepted),
            "copy": track(COPY, &self.stats.copy_reached, &self.stats.copy_accepted),
        });
        if self.verify_pricing_active() {
            snapshot["verify_pricing"] = serde_json::json!({
                "mode": if self.pricing.union_pricing { "union" } else { "share" },
                "row_ms": self.pricing.effective_row_ms(),
                "share": self.pricing.effective_share(),
                "fixed_ms": self.pricing.effective_fixed_ms(),
                "conf_gate": self.pricing.effective_conf_gate(),
            });
        }
        snapshot
    }
}

fn logit(kind: HeadScore, score: f32) -> f64 {
    let score = f64::from(score);
    match kind {
        HeadScore::Probability | HeadScore::CandidateProbability => {
            let p = score.clamp(1e-6, 1. - 1e-6);
            (p / (1. - p)).ln()
        }
        HeadScore::Logit => score.clamp(-30., 30.),
        HeadScore::None => unreachable!("no per-token score"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(block: usize) -> DraftHistory {
        DraftHistory::new(DrafterSpec { block, head: HeadScore::None, copy: 0 }, DraftControl::History)
    }

    fn outcome(id: u64, proposed: usize, accepted: usize) -> DraftOutcome {
        DraftOutcome { id, proposed, accepted, censored: false }
    }

    /// Deterministic uniform draws in [0, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        /// Leading positions of `n` accepted at `rate` each.
        fn accepted(&mut self, n: usize, rate: f64) -> usize {
            (0..n).take_while(|_| self.next() < rate).count()
        }
    }

    #[test]
    fn a_cold_server_drafts_the_whole_block() {
        let mut policy = policy(7);
        assert_eq!(policy.plan(&[(1, 7), (2, 3), (3, 0)], 64), [7, 3, 0]);
        assert_eq!(policy.probability(9, 6), 1.);
    }

    #[test]
    fn probability_is_the_request_window_shrunk_to_the_server_rate() {
        let mut policy = policy(4);
        // Another request teaches the server: position 0 accepted 3 of 4, position 1 1 of 3.
        for accepted in [2, 1, 1, 0] {
            policy.plan(&[(9, 4)], 64);
            policy.observe(&[outcome(9, 4, accepted)], false);
        }
        assert_eq!(policy.probability(1, 0), 0.75);
        assert!((policy.probability(1, 1) - 1. / 3.).abs() < 1e-12);
        // Request 1 accepts position 0 twice and misses it once.
        for accepted in [1, 0, 1] {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, accepted)], false);
        }
        assert_eq!(policy.requests[&1].prior_strength(), 0.);
        assert!((policy.probability(1, 0) - 2. / 3.).abs() < 1e-12);
    }

    #[test]
    fn each_position_is_judged_alone_and_the_stop_is_explored() {
        let mut policy = policy(7);
        // Position 2 misses every time it is reached; positions 0 and 1 never do.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 7)], 64);
            policy.observe(&[outcome(1, 7, 2)], false);
        }
        assert!(policy.probability(1, 0) > KEEP_CUT && policy.probability(1, 1) > KEEP_CUT);
        assert!(policy.probability(1, 2) <= KEEP_CUT);
        // Two kept positions plus the explored stop; nothing past it.
        assert_eq!(policy.plan(&[(1, 7)], 64), [3]);
        let trace = policy.observe(&[outcome(1, 3, 2)], true).unwrap();
        let positions = &trace.requests[0].positions;
        assert_eq!(positions.iter().map(|p| p.explore).collect::<Vec<_>>(), [false, false, true]);
        assert_eq!(positions.iter().map(|p| p.outcome).collect::<Vec<_>>(), [Some(true), Some(true), Some(false)]);
        // Position 2 was explored from the second round on: one miss already puts it under the cut.
        assert_eq!((policy.stats().explored, policy.stats().explore_accepted), (8, 0));
    }

    #[test]
    fn server_prior_fades_exactly_to_zero_and_unknown_positions_explore() {
        let mut policy = policy(7);
        assert_eq!(Request::default().prior_strength(), 8.);
        for round in 0..12 {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 1)], false);
            let request = &policy.requests[&1];
            if round + 1 >= FADE_ROUNDS as usize { assert_eq!(request.prior_strength(), 0.); }
        }
        assert_eq!(policy.probability(1, 1), 0., "unreached suffix must not inherit the server after fade");
        assert_eq!(policy.plan(&[(1, 7)], 64), [2], "one known position plus unknown explore");
    }

    #[test]
    fn prose_request_overcomes_code_conditioned_server_within_its_window() {
        let mut policy = policy(7);
        for _ in 0..40 {
            policy.plan(&[(9, 7)], 64);
            policy.observe(&[outcome(9, 7, 7)], false);
        }
        // First position always agrees; each subsequent position agrees with
        // probability .3. This deterministic ten-round cycle reaches P2 on
        // every round and accepts it exactly three times.
        let accepted = [1, 1, 2, 1, 1, 2, 1, 1, 2, 1];
        let mut shortened = None;
        for round in 0..REQUEST_WINDOW {
            let depth = policy.plan(&[(1, 7)], 64)[0];
            policy.observe(&[outcome(1, depth, accepted[round].min(depth))], false);
            if policy.plan(&[(1, 7)], 64)[0] <= 3 { shortened = Some(round + 1); break; }
        }
        assert!(shortened.is_some(), "code-conditioned prior prevents request adaptation");
    }

    #[test]
    fn a_suppressed_position_recovers_within_the_request_window() {
        let mut policy = policy(5);
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 5)], 64);
            policy.observe(&[outcome(1, 5, 1)], false);
        }
        // Position 1 is suppressed for the request and for the server.
        assert_eq!(policy.plan(&[(1, 5)], 64), [2]);
        policy.observe(&[outcome(1, 2, 1)], false);
        // The drafter turns good: every explore of position 1 is now accepted.
        let mut rounds = 0;
        loop {
            let length = policy.plan(&[(1, 5)], 64)[0];
            if policy.requests[&1].pending.as_ref().unwrap().keep >= 2 { policy.observe(&[outcome(1, length, length)], false); break; }
            assert_eq!(length, 2);
            policy.observe(&[outcome(1, length, length)], false);
            rounds += 1;
            assert!(rounds <= REQUEST_WINDOW, "position 1 still suppressed after a full window");
        }
        // And the block refills one explored position at a time.
        for _ in 0..REQUEST_WINDOW {
            let length = policy.plan(&[(1, 5)], 64)[0];
            policy.observe(&[outcome(1, length, length)], false);
        }
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
    }

    #[test]
    fn rounds_without_a_reach_age_out_of_the_request_window() {
        let mut policy = policy(4);
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 4)], 64);
            policy.observe(&[outcome(1, 4, 0)], false);
        }
        assert_eq!(policy.requests[&1].counts(NEURAL, 0), (0, 8));
        // Eight rounds with no room (no drafts) push the misses out.
        for _ in 0..REQUEST_WINDOW {
            assert_eq!(policy.plan(&[(1, 0)], 64), [0]);
            policy.observe(&[outcome(1, 0, 0)], false);
        }
        assert_eq!(policy.requests[&1].counts(NEURAL, 0), (0, 0));
    }

    #[test]
    fn no_request_stays_at_one_draft_when_real_acceptance_is_high() {
        for block in [3, 5, 7, 8, 16] {
            let mut policy = policy(block);
            let mut rng = Rng(block as u64);
            // Start from the worst state: every window says position 0 always misses.
            for _ in 0..SERVER_WINDOW {
                policy.plan(&[(1, block)], 64);
                policy.observe(&[outcome(1, block, 0)], false);
            }
            assert_eq!(policy.plan(&[(1, block)], 64), [1]);
            policy.observe(&[outcome(1, 1, 0)], false);
            let (mut short, mut drafts, mut fixed) = (0, 0, 0);
            let rounds = 2000;
            for round in 0..rounds {
                let length = policy.plan(&[(1, block)], 64)[0];
                let run = rng.accepted(block, 0.92);
                policy.observe(&[outcome(1, length, run.min(length))], false);
                if round >= 400 {
                    short += usize::from(length <= 1);
                    drafts += run.min(length);
                    fixed += run;
                }
            }
            assert!(short * 50 < rounds - 400, "block {block}: {short} short rounds");
            // The product rule verifies the prefix whose estimated survival stays above the
            // cut: native blocks keep nearly every accepted token, a 16-wide block gives up
            // its unlikely tail (0.92^k falls under 0.3 past k = 14, sooner on noisy windows).
            let floor = if block <= 8 { 0.97 } else { 0.8 };
            assert!(drafts as f64 >= floor * fixed as f64, "block {block}: kept {drafts} of {fixed}");
        }
    }

    #[test]
    fn the_server_window_rolls() {
        let mut policy = policy(2);
        for _ in 0..SERVER_WINDOW {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 0)], false);
            policy.release(1);
        }
        assert_eq!(policy.probability(2, 0), 0.);
        for round in 1..=SERVER_WINDOW {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 1)], false);
            policy.release(1);
            assert!((policy.probability(2, 0) - round as f64 / SERVER_WINDOW as f64).abs() < 1e-12);
        }
        assert_eq!(policy.server[NEURAL][0].len, SERVER_WINDOW);
        // Position 1 was never reached: still cold.
        assert_eq!(policy.server[NEURAL][1].len, 0);
        assert_eq!(policy.stats().position_reached, [2 * SERVER_WINDOW as u64, 0]);
    }

    #[test]
    fn censored_rounds_and_unreached_positions_are_not_misses() {
        let mut policy = policy(5);
        policy.plan(&[(1, 5)], 64);
        // Accepted two, then a stop token: position 2 was never judged.
        policy.observe(&[DraftOutcome { id: 1, proposed: 5, accepted: 2, censored: true }], false);
        assert_eq!(policy.stats().position_reached, [1, 1, 0, 0, 0]);
        assert_eq!(policy.stats().position_accepted, [1, 1, 0, 0, 0]);
        policy.plan(&[(1, 5)], 64);
        // A real miss at position 2: positions 3 and 4 stay unreached.
        policy.observe(&[outcome(1, 5, 2)], false);
        assert_eq!(policy.stats().position_reached, [2, 2, 1, 0, 0]);
        assert_eq!(policy.stats().position_accepted, [2, 2, 0, 0, 0]);
        assert_eq!(policy.requests[&1].counts(NEURAL, 2), (0, 1));
        assert_eq!(policy.requests[&1].counts(NEURAL, 3), (0, 0));
        // Grammar truncation: only what was verified is booked.
        policy.plan(&[(1, 5)], 64);
        policy.observe(&[outcome(1, 1, 1)], false);
        assert_eq!(policy.stats().position_reached, [3, 2, 1, 0, 0]);
    }

    #[test]
    fn trained_head_keeps_while_the_calibrated_product_clears_the_cut_and_explores_the_stop() {
        let spec = DrafterSpec { block: 4, head: HeadScore::Probability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        // Each position clears 0.3 alone, but 0.7 * 0.6 = 0.42 > 0.3 and 0.42 * 0.6 = 0.252 does not.
        assert_eq!(policy.refine(1, 4, Some(&[0.7, 0.6, 0.6, 0.99])), 3);
        let trace = policy.observe(&[outcome(1, 3, 2)], true).unwrap();
        let req = &trace.requests[0];
        assert_eq!((req.keep, req.proposed), (2, 3));
        let explore = &req.positions[2];
        assert!(explore.explore && explore.calibrated.unwrap() > KEEP_CUT, "the stop is the product, not the token");
        assert_eq!(explore.outcome, Some(false));
        assert_eq!(policy.stats().explored, 1);
    }

    #[test]
    fn raw_probability_is_calibrated_online_on_reached_positions_and_keyed_by_product() {
        let spec = DrafterSpec { block: 4, head: HeadScore::CandidateProbability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        // A cold calibration is the identity: 0.9 * 0.5 = 0.45 keeps two, 0.45 * 0.6 = 0.27 stops.
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        assert_eq!(policy.refine(1, 4, Some(&[0.9, 0.5, 0.6, 0.99])), 3);
        policy.observe(&[outcome(1, 3, 0)], false);
        // Overconfident 0.9 that the target keeps rejecting at position 0.
        for _ in 0..64 {
            assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
            policy.refine(1, 4, Some(&[0.9; 4]));
            policy.observe(&[outcome(1, 1, 0)], false);
        }
        // Only reached positions train: position 0 was judged every round, position 3 never.
        assert!(policy.platt[0].theta != [1., 0.] && policy.platt[3].theta == [1., 0.]);
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        // Calibrated 0.9 at position 0 is now under the cut: nothing kept, only the explore.
        assert_eq!(policy.refine(1, 4, Some(&[0.9, 0.99, 0.99, 0.99])), 1);
        let trace = policy.observe(&[outcome(1, 1, 0)], true).unwrap();
        let first = &trace.requests[0].positions[0];
        assert!(first.calibrated.unwrap() < KEEP_CUT && first.score == first.calibrated);
        assert!((first.head.unwrap() - 0.9).abs() < 1e-6, "the raw score stays in the trace");
    }

    /// Rounds whose time is exactly `base + per_row * rows` at each listed row count.
    fn feed(cost: &mut RoundCost, context: usize, base: f64, per_row: f64, rows: &[usize], repeats: usize) {
        for _ in 0..repeats { for &r in rows { cost.observe(context, r, base + per_row * r as f64); } }
    }

    #[test]
    fn round_cost_is_cold_until_warm_then_recovers_the_line_per_band() {
        let mut cost = RoundCost::default();
        // Cold: no line, the history cut.
        assert_eq!((cost.ratio(0, 8), cost.cut(0, 8)), (None, KEEP_CUT));
        // One row count alone never identifies a line, however many rounds.
        feed(&mut cost, 0, 0.040, 0.002, &[64], 100);
        assert_eq!(cost.cut(0, 8), KEEP_CUT);
        // Two row counts, warm: N = 40 ms, e = 2 ms/row.
        feed(&mut cost, 0, 0.040, 0.002, &[8, 32], 20);
        let (intercept, slope) = cost.line(0).unwrap();
        assert!((intercept - 0.040).abs() < 1e-9 && (slope - 0.002).abs() < 1e-9);
        // x = (N / n) / e: 20 at C1, 2.5 at C8.
        assert!((cost.ratio(0, 1).unwrap() - 20.).abs() < 1e-6 && (cost.ratio(0, 8).unwrap() - 2.5).abs() < 1e-6);
        // Bands are independent: 128K is still cold.
        assert_eq!(cost.cut(131_072, 8), KEEP_CUT);
    }

    #[test]
    fn clamped_cut_is_k_over_x_plus_m_within_its_clamps() {
        let mut cost = RoundCost::default();
        feed(&mut cost, 40_000, 0.040, 0.002, &[8, 32, 64], 20);
        let expect = |n: usize| (clamped::K / ((0.040 / n as f64) / 0.002 + clamped::M)).clamp(clamped::LO, clamped::HI);
        for n in [1, 2, 4, 8, 16] { assert!((cost.cut(40_000, n) - expect(n)).abs() < 1e-9, "C{n}"); }
        // C1: x = 20, 2 / 21 < LO, so the cut is LO. C16: x = 1.25, 2 / 2.25 > HI, so HI.
        assert_eq!((cost.cut(40_000, 1), cost.cut(40_000, 16)), (clamped::LO, clamped::HI));
        assert!(cost.cut(40_000, 4) > clamped::LO && cost.cut(40_000, 4) < clamped::HI);
    }

    #[test]
    fn round_cost_follows_a_changed_regime() {
        let mut cost = RoundCost::default();
        feed(&mut cost, 0, 0.040, 0.002, &[8, 32], 40);
        feed(&mut cost, 0, 0.040, 0.008, &[8, 32], 40);
        // Forty rounds per point at decay 0.9 forget the old slope.
        assert!((cost.line(0).unwrap().1 - 0.008).abs() < 1e-4);
    }

    #[test]
    fn clamped_keeps_by_the_same_product_against_the_round_cut() {
        let spec = DrafterSpec { block: 4, head: HeadScore::Probability, copy: 0 };
        let mut fixed = DraftHistory::new(spec, DraftControl::History);
        let mut clamped = DraftHistory::new(spec, DraftControl::History).with_cut_rule(CutRule::Clamped);
        let scores = [0.9, 0.6, 0.7, 0.6];
        // Cold clamped is exactly history: cut 0.3, 0.9*0.6*0.7 = 0.378 > 0.3 keeps three.
        for policy in [&mut fixed, &mut clamped] {
            policy.begin_round(0, 8);
            assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
            assert_eq!(policy.refine(1, 4, Some(&scores)), 4);
            policy.observe(&[outcome(1, 4, 4)], false);
        }
        // Warm the cost so C8 lands on HI = 0.45: 0.9*0.6 = 0.54 > 0.45, *0.7 = 0.378 < 0.45.
        for r in [8, 32, 64] { for _ in 0..20 { clamped.observe_cost(0, r, 0.010 + 0.002 * r as f64); } }
        clamped.begin_round(0, 8);
        assert_eq!(clamped.round_cut(), clamped::HI);
        assert_eq!(clamped.plan(&[(1, 4)], 64), [4]);
        assert_eq!(clamped.refine(1, 4, Some(&scores)), 3, "two kept plus the explore");
        // history ignores the cost entirely.
        for r in [8, 32, 64] { for _ in 0..20 { fixed.observe_cost(0, r, 0.010 + 0.002 * r as f64); } }
        fixed.begin_round(0, 8);
        assert_eq!(fixed.round_cut(), KEEP_CUT);
    }

    #[test]
    fn settle_ranks_next_scored_token_and_preserves_prefixes() {
        for (head, a, b) in [(HeadScore::CandidateProbability, [0.6, 0.99], [0.9, 0.8]),
            (HeadScore::Logit, [0., 4.], [2., 1.])] {
            let mut policy = DraftHistory::new(DrafterSpec { block: 2, head, copy: 0 }, DraftControl::History);
            assert_eq!(policy.plan(&[(1, 2), (2, 2)], 4), [2, 2]);
            assert_eq!(policy.refine(1, 2, Some(&a)), 2);
            assert_eq!(policy.refine(2, 2, Some(&b)), 2);
            assert_eq!(policy.settle(&[1, 2], 4), [0, 2]);
        }
    }

    #[test]
    fn unscored_mtp_ignores_scores() {
        let mut policy = policy(4);
        for _ in 0..REQUEST_WINDOW {
            let proposed = policy.plan(&[(1, 4)], 64)[0];
            policy.observe(&[outcome(1, proposed, 1)], false);
        }
        assert_eq!(policy.plan(&[(1, 4)], 64), [2]);
        assert_eq!(policy.refine(1, 2, Some(&[0.9, 0.01])), 2);
    }

    #[test]
    fn head_calibration_trains_on_reached_positions_only() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::Fixed(3));
        let before = policy.platt[2].theta;
        // An overconfident head at position 0: says 0.88, accepted half the time.
        for round in 0..400 {
            policy.plan(&[(1, 3)], 64);
            policy.refine(1, 3, Some(&[2., 2., 2.]));
            policy.observe(&[outcome(1, 3, round % 2)], false);
        }
        let calibrated = policy.platt[0].apply(2.);
        assert!((calibrated - 0.5).abs() < 0.1, "calibrated {calibrated}");
        // Position 1 was reached on accepted rounds only and always missed; position 2 never.
        assert!(policy.platt[1].apply(2.) < 0.2);
        assert_eq!(policy.platt[2].theta, before);
    }

    #[test]
    fn the_row_budget_goes_to_the_most_probable_positions() {
        let mut policy = policy(4);
        // Request 1 accepts everything, request 2 only position 0, request 3 nothing.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 4), (2, 4), (3, 4)], 64);
            policy.observe(&[outcome(1, 4, 4), outcome(2, 4, 1), outcome(3, 4, 0)], false);
        }
        let requests = [(1, 4), (2, 4), (3, 4)];
        // Unbound: 4 kept, 1 kept + explore, explore alone.
        assert_eq!(policy.plan(&requests, 64), [4, 2, 1]);
        policy.observe(&[outcome(1, 4, 4), outcome(2, 2, 1), outcome(3, 1, 0)], false);
        // Three anchors plus five drafts: the explores (lowest probability) go first.
        assert_eq!(policy.plan(&requests, 8), [4, 1, 0]);
        policy.observe(&[outcome(1, 4, 4), outcome(2, 1, 1), outcome(3, 0, 0)], false);
        // Allocate by probability, not a fixture-specific cross-position rank.
        let mut unbounded = policy.clone();
        let wanted = unbounded.plan(&requests, 64);
        let granted = policy.plan(&requests, 6);
        assert_eq!(granted.iter().sum::<usize>(), 3);
        // Only each prefix's next row is eligible: a later p=1 cannot
        // outrank another request before its lower-p predecessor is granted.
        let mut replayed = vec![0usize; requests.len()];
        for _ in 0..granted.iter().sum::<usize>() {
            let eligible: Vec<_> = requests.iter().enumerate().filter(|(index, _)| replayed[*index] < wanted[*index])
                .map(|(index, &(id, _))| (index, unbounded.probability(id, replayed[index]))).collect();
            let best = eligible.iter().map(|(_, p)| *p).fold(f64::NEG_INFINITY, f64::max);
            let chosen = eligible.iter().filter(|(index, p)| *p == best && replayed[*index] < granted[*index])
                .min_by_key(|(index, _)| (replayed[*index], requests[*index].0))
                .expect("granted prefix must include a highest-probability eligible row").0;
            assert!(eligible.iter().all(|(_, p)| best >= *p));
            replayed[chosen] += 1;
        }
        assert_eq!(replayed, granted);
        let cut = policy.stats().budget_cut;
        assert!(cut >= 4);
        policy.observe(&[outcome(1, 2, 2), outcome(2, 1, 1), outcome(3, 0, 0)], false);
        // Anchors alone.
        assert_eq!(policy.plan(&requests, 3), [0, 0, 0]);
        // Equal probabilities alternate, the older request first.
        let mut policy = self::policy(4);
        assert_eq!(policy.plan(&[(7, 4), (5, 4)], 5), [1, 2]);
    }

    #[test]
    fn fixed_and_off_ignore_history_but_keep_recording_it() {
        let spec = DrafterSpec { block: 7, head: HeadScore::None, copy: 32 };
        let mut fixed = DraftHistory::new(spec, DraftControl::Fixed(9));
        assert_eq!(fixed.control(), DraftControl::Fixed(7));
        for _ in 0..REQUEST_WINDOW {
            assert_eq!(fixed.plan(&[(1, 7), (2, 3)], 64), [7, 3]);
            assert_eq!(fixed.extend_copy(1, 32), 0);
            fixed.observe(&[outcome(1, 7, 0), outcome(2, 3, 0)], false);
        }
        assert_eq!(fixed.stats().position_reached[0], 16);
        assert_eq!(fixed.stats().explored, 0);
        // The row budget still caps a fixed width.
        assert_eq!(fixed.plan(&(0..16).map(|id| (id, 7)).collect::<Vec<_>>(), 24).iter().sum::<usize>(), 8);
        let mut off = DraftHistory::new(spec, DraftControl::Off);
        assert_eq!(off.plan(&[(1, 7)], 64), [0]);
        assert_eq!(off.max_positions(), 0);
    }

    #[test]
    fn copies_are_a_second_track_that_starts_at_one_explored_position() {
        let spec = DrafterSpec { block: 4, head: HeadScore::None, copy: 32 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let mut lengths = Vec::new();
        for _ in 0..40 {
            assert_eq!(policy.plan(&[(1, 64)], 64), [4]);
            assert_eq!(policy.refine(1, 4, None), 4);
            let copy = policy.extend_copy(1, 32);
            lengths.push(copy);
            assert_eq!(policy.settle(&[1], 64), [4 + copy]);
            policy.observe(&[outcome(1, 4 + copy, 4 + copy)], false);
        }
        assert_eq!(lengths[0], 1);
        assert!(lengths.windows(2).all(|pair| pair[1] >= pair[0] && pair[1] <= pair[0] + 1), "{lengths:?}");
        assert_eq!(*lengths.last().unwrap(), 32);
        assert_eq!(policy.stats().copy_reached[0], 40);
        // A neural miss leaves the copy track untouched.
        policy.plan(&[(1, 64)], 64);
        policy.extend_copy(1, 32);
        policy.settle(&[1], 64);
        let before = policy.stats().copy_reached.clone();
        policy.observe(&[outcome(1, 36, 2)], false);
        assert_eq!(policy.stats().copy_reached, before);
        // Copy rejections shorten the copy, never the neural draft.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 64)], 64);
            let copy = policy.extend_copy(1, 32);
            policy.settle(&[1], 64);
            policy.observe(&[outcome(1, 4 + copy, 4)], false);
        }
        assert_eq!(policy.plan(&[(1, 64)], 64), [4]);
        assert_eq!(policy.extend_copy(1, 32), 1);
        // The copy shares the round's row budget and the request's room.
        assert_eq!(policy.settle(&[1], 5), [4]);
        policy.observe(&[outcome(1, 4, 4)], false);
        policy.plan(&[(1, 4)], 64);
        assert_eq!(policy.extend_copy(1, 32), 0);
    }

    #[test]
    fn interleaved_lanes_keep_their_own_plans() {
        let mut policy = policy(5);
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
        assert_eq!(policy.plan(&[(2, 2)], 64), [2]);
        policy.observe(&[outcome(1, 5, 5)], false);
        let trace = policy.observe(&[outcome(2, 2, 0)], true).unwrap();
        assert_eq!((trace.requests[0].room, trace.requests[0].neural), (2, 2));
        policy.release(1);
        policy.release(2);
        assert!(policy.requests.is_empty());
    }

    #[test]
    fn shared_explore_adds_only_one_exact_row_and_drops_dependent_copy_suffixes() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 2 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids = [31, 11, 21, 41, 51];
        assert_eq!(policy.plan(&ids.map(|id| (id, 5)), 64), [3; 5]);
        for id in ids {
            assert_eq!(policy.refine(id, 3, Some(&[8., -4., -8.])), 2);
            assert_eq!(policy.extend_copy(id, 2), 1);
        }
        let granted = policy.settle_with_padding(&ids, 64, |_| None);
        assert_eq!(granted, [1, 3, 1, 1, 1]);
        let trace = policy.observe(&ids.into_iter().zip(granted).map(|(id, n)| outcome(id, n, 1)).collect::<Vec<_>>(), true).unwrap();
        assert_eq!(trace.policy, "history");
        assert_eq!(policy.stats().position_reached, [5, 1, 0]);
    }

    #[test]
    fn warm_clamped_uses_the_same_single_explore_budget() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Probability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History).with_cut_rule(CutRule::Clamped);
        for rows in [8, 32, 64] {
            for _ in 0..20 { policy.observe_cost(0, rows, 0.010 + 0.002 * rows as f64); }
        }
        policy.begin_round(0, 8);
        assert_eq!(policy.round_cut(), clamped::HI);
        let ids = [2, 1];
        assert_eq!(policy.plan(&[(2, 3), (1, 3)], 64), [3; 2]);
        for id in ids { assert_eq!(policy.refine(id, 3, Some(&[0.9, 0.45, 0.4])), 2); }
        assert_eq!(policy.settle_with_padding(&ids, 64, |_| None), [1, 2]);
    }

    #[test]
    fn shared_explore_keeps_token_only_identical_to_history() {
        let mut baseline = policy(3);
        let mut shared = policy(3);
        let requests = [(21, 3), (11, 3)];
        for _ in 0..8 {
            let expected = baseline.plan(&requests, 64);
            assert_eq!(shared.plan(&requests, 64), expected);
            assert_eq!(shared.settle_with_padding(&[21, 11], 64, |_| Some(64)), expected);
            let observed = [outcome(21, expected[0], 0), outcome(11, expected[1], 0)];
            shared.observe(&observed, false);
            baseline.observe(&observed, false);
        }
        assert_eq!(shared.stats(), baseline.stats());
    }

    #[test]
    fn shared_explore_prefers_staleness_then_cut_distance_and_checks_padding() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids = [1, 2, 3];
        let requests = ids.map(|id| (id, 3));
        let plan = |policy: &mut DraftHistory| {
            policy.plan(&requests, 64);
            for (id, stop) in [(1, -8.), (2, -1.8), (3, -1.)] {
                assert_eq!(policy.refine(id, 3, Some(&[8., stop, -8.])), 2);
            }
        };
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [1, 1, 2]);
        policy.observe(&[outcome(1, 1, 1), outcome(2, 1, 1), outcome(3, 2, 1)], false);
        assert_eq!(policy.last_judged[1][score_bin(HeadScore::Logit, -1.)], 1);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [1, 2, 1]);
        policy.last_judged[1][score_bin(HeadScore::Logit, -1.8)] = 1;
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, |rows| Some(rows.next_multiple_of(4))), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, Some), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, |rows| Some(if rows <= 6 { 8 } else { 16 })), [1; 3]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 6, |rows| Some(rows.next_multiple_of(4))), [1; 3]);
        policy.plan(&[(1, 3)], 64);
        assert_eq!(policy.refine(1, 3, Some(&[-8., -8., -8.])), 1);
        assert_eq!(policy.settle_with_padding(&[1], 64, |rows| Some(rows.next_multiple_of(4))), [1]);
    }

    #[test]
    fn trace_records_probability_counts_explore_and_head() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        for _ in 0..4 {
            policy.plan(&[(1, 3)], 64);
            assert_eq!(policy.refine(1, 3, Some(&[3., -2., 0.])), 2);
            policy.observe(&[outcome(1, 2, 1)], false);
        }
        assert_eq!(policy.plan(&[(1, 3)], 64), [3]);
        assert_eq!(policy.refine(1, 3, Some(&[3., -2., 0.])), 2);
        let trace = policy.observe(&[outcome(1, 2, 2)], true).unwrap();
        let value = serde_json::to_value(&trace).unwrap();
        assert_eq!(value["policy"], "history");
        let explore = &value["requests"][0]["positions"][1];
        assert_eq!(explore["track"], "neural");
        assert_eq!((explore["accepted"].as_u64(), explore["reached"].as_u64()), (Some(0), Some(4)));
        assert_eq!(explore["server"], 0.);
        assert_eq!(explore["server_reached"], 4);
        assert_eq!(explore["p"], 0.);
        assert_eq!(explore["explore"], true);
        assert_eq!(explore["head"], -2.);
        assert_eq!(explore["score"], explore["calibrated"]);
        assert!(explore["calibrated"].as_f64().unwrap() < KEEP_CUT);
        assert_eq!(explore["outcome"], true);
        let snapshot = policy.snapshot();
        assert_eq!(snapshot["positions"][0]["reached"], 5);
        assert_eq!(snapshot["explored"], 5);
        assert_eq!((value["rounds"].as_u64(), value["short_rounds"].as_u64()), (Some(5), Some(0)));
        assert_eq!(value["short_share"], 0.);
        assert_eq!(snapshot["short_share"], 0.);
    }

    fn priced_history(block: usize, share: f64, conf_gate: f64) -> DraftHistory {
        DraftHistory::new(DrafterSpec { block, head: HeadScore::Probability, copy: 0 },
            DraftControl::History)
            .with_verify_pricing(true, 2.0, share, conf_gate)
    }

    fn union_history(block: usize, copy: usize, row_fixed_ms: f64, conf_gate: f64) -> DraftHistory {
        DraftHistory::new(DrafterSpec { block, head: HeadScore::Probability, copy },
            DraftControl::History)
            .with_verify_pricing(true, 2.0, 0.5, conf_gate)
            .with_union_pricing(true, row_fixed_ms)
    }

    fn warm_base(policy: &mut DraftHistory, base_ms: f64) {
        let row_ms = policy.pricing.rows_ms(1);
        policy.observe_cost(0, 1, (base_ms + row_ms) / 1000.0);
        policy.begin_round(0, 1);
    }

    #[test]
    fn verify_pricing_shrinks_marginal_row_cost_with_batch_rows() {
        let pricing = VerifyPricing { enabled: true, row_ms: 2.0, share: 0.5, conf_gate: 0.0,
            ..VerifyPricing::default() };
        // C1 reference rows pay the measured +2 ms per extra row.
        assert_eq!(pricing.marginal_ms(0), 2.0);
        assert_eq!(pricing.marginal_ms(4), 2.0);
        // C4/C8 waves share expert reads: 16 and 32 row batches price lower.
        assert!((pricing.marginal_ms(16) - 1.0).abs() < 1e-12);
        assert!((pricing.marginal_ms(32) - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!(pricing.marginal_ms(16) < pricing.marginal_ms(4));
        assert!(pricing.marginal_ms(32) < pricing.marginal_ms(16));
        // Concave row cost: a 16-row batch costs less than four 4-row batches.
        assert!((pricing.rows_ms(4) - 8.0).abs() < 1e-12);
        assert!(pricing.rows_ms(16) < 4.0 * pricing.rows_ms(4));
        // share 0 keeps the linear C1 slope at every batch size.
        let flat = VerifyPricing { share: 0.0, ..pricing };
        assert!((flat.rows_ms(16) - 32.0).abs() < 1e-12);
    }

    #[test]
    fn priced_verify_selects_expected_tokens_per_ms_without_a_forced_explore() {
        // base 30 ms; V(1..6) = 2, 4, 6, 8, 10, 11.789 ms for row_ms=2, share=0.5.
        let mut policy = priced_history(5, 0.5, 0.1);
        warm_base(&mut policy, 30.0);
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
        // Rates by k: 1/32, 1.9/34, 2.62/36, 3.124/38, 3.376/40 (best), 3.4768/41.789.
        policy.refine(1, 5, Some(&[0.9, 0.8, 0.7, 0.5, 0.4]));
        assert_eq!(policy.allocate_priced(&[1], 64, 0), [4]);
        // The confidence gate stops a request's prefix at the first low row.
        let mut gated = priced_history(4, 0.5, 0.6);
        warm_base(&mut gated, 30.0);
        gated.plan(&[(7, 4)], 64);
        gated.refine(7, 4, Some(&[0.9, 0.8, 0.5, 0.9]));
        assert_eq!(gated.allocate_priced(&[7], 64, 0), [2]);
        // Below the gate everywhere the priced policy verifies the anchor only:
        // no unconditional explore row remains.
        assert_eq!(gated.plan(&[(7, 4)], 64), [4]);
        gated.refine(7, 4, Some(&[0.5, 0.9, 0.9, 0.9]));
        assert_eq!(gated.allocate_priced(&[7], 64, 0), [0]);
        let trace = gated.observe(&[outcome(7, 0, 0)], true).unwrap();
        assert!(trace.requests[0].positions.is_empty());
    }

    #[test]
    fn priced_verify_allocates_batch_prefixes_by_landing_survival() {
        let mut policy = priced_history(4, 0.5, 0.1);
        warm_base(&mut policy, 30.0);
        policy.begin_round(0, 2);
        assert_eq!(policy.plan(&[(1, 4), (2, 4)], 64), [4, 4]);
        // High-confidence request 1 outranks request 2 at every prefix; a
        // two-row budget grants only request 1's two leading drafts.
        policy.refine(1, 4, Some(&[0.9, 0.9, 0.9, 0.9]));
        policy.refine(2, 4, Some(&[0.5, 0.5, 0.5, 0.5]));
        assert_eq!(policy.allocate_priced(&[1, 2], 4, 0), [2, 0]);
        // With more requests (higher batch rows) an extra row changes the
        // objective, but each request still keeps a leading prefix.
        policy.begin_round(0, 4);
        assert_eq!(policy.plan(&[(1, 4), (2, 4), (3, 4), (4, 4)], 64), [4; 4]);
        for id in 1..=4 { policy.refine(id, 4, Some(&[0.6, 0.4, 0.3, 0.2])); }
        let allocated = policy.allocate_priced(&[1, 2, 3, 4], 64, 0);
        assert_eq!(allocated, [2, 2, 2, 2]);
        let total_rows: usize = 4 + allocated.iter().sum::<usize>();
        assert_eq!(policy.pending_rows(&[1, 2, 3, 4]), total_rows);
    }

    #[test]
    fn priced_copy_settle_keeps_neural_rows_and_trims_copy_prefixes() {
        let mut policy = DraftHistory::new(
            DrafterSpec { block: 3, head: HeadScore::Probability, copy: 8 }, DraftControl::History)
            .with_verify_pricing(true, 2.0, 0.5, 0.1);
        warm_base(&mut policy, 30.0);
        assert_eq!(policy.plan(&[(1, 3)], 64), [3]);
        policy.refine(1, 3, Some(&[0.9, 0.8, 0.7]));
        assert_eq!(policy.allocate_priced(&[1], 64, 0), [3]);
        let pending = policy.requests.get_mut(&1).unwrap().pending.as_mut().unwrap();
        pending.granted[COPY] = 2;
        pending.planned[COPY] = [0.9, 0.4, 0.1].into_iter().map(|p| Planned {
            p, score: None, calibrated: None, accepted: 0, reached: 0, server: p, server_reached: 1,
        }).collect();
        // Anchor + 3 neural rows leave one copy row inside the 5-row budget.
        assert_eq!(policy.settle_copy(&[1], 5), [4]);
        let pending = policy.requests.get(&1).unwrap().pending.as_ref().unwrap();
        assert_eq!((pending.granted[NEURAL], pending.granted[COPY], pending.planned[COPY].len()), (3, 1, 1));
        assert_eq!(policy.stats().budget_cut, 1);
    }

    #[test]
    fn priced_allocation_charges_fixed_rows_in_budget_and_cost() {
        let mut policy = priced_history(4, 0.5, 0.1);
        warm_base(&mut policy, 30.0);
        policy.begin_round(0, 2);
        assert_eq!(policy.plan(&[(1, 4), (2, 4)], 64), [4, 4]);
        policy.refine(1, 4, Some(&[0.9, 0.9, 0.9, 0.9]));
        policy.refine(2, 4, Some(&[0.5, 0.5, 0.5, 0.5]));
        // One fixed row leaves room for only one priced draft under max_rows=4.
        assert_eq!(policy.allocate_priced(&[1, 2], 4, 1), [1, 0]);
        // With no score head, pricing is inactive and the snapshot omits it.
        let unscored = DraftHistory::new(DrafterSpec { block: 4, head: HeadScore::None, copy: 0 },
            DraftControl::History).with_verify_pricing(true, 2.0, 0.5, 0.1);
        assert!(!unscored.verify_pricing_active());
        assert!(unscored.snapshot().get("verify_pricing").is_none());
        assert!(priced_history(4, 0.5, 0.1).snapshot()["verify_pricing"].is_object());
    }

    #[test]
    fn union_marginal_price_anchors_at_draft_row_ms_and_saturates() {
        let pricing = VerifyPricing { enabled: true, row_ms: 2.0, share: 0.5, conf_gate: 0.1,
            union_pricing: true, row_fixed_ms: 0.5 };
        // C1 reference batch/depth 1 anchors at DRAFT_ROW_MS.
        assert!((pricing.marginal_ms_at(4, 1) - 2.0).abs() < 1e-12);
        // A row never costs more than the flat single-row anchor, even at
        // small M_cur where raw union occupancy is above the reference.
        assert!((pricing.marginal_ms_at(0, 1) - 2.0).abs() < 1e-12);
        assert!(pricing.marginal_ms_at(1, 1) <= 2.0);
        assert!(pricing.rows_ms(4) <= 8.0 + 1e-12);
        // Strictly more expensive batch rows lower the marginal row price.
        assert!(pricing.marginal_ms_at(4, 1) > pricing.marginal_ms_at(8, 1));
        assert!(pricing.marginal_ms_at(8, 1) > pricing.marginal_ms_at(16, 1));
        assert!(pricing.marginal_ms_at(16, 1) > pricing.marginal_ms_at(32, 1));
        // Same-request depth also lowers price (strict through the six-row table
        // and beyond) while total batch cost strictly increases with rows.
        let mut previous = pricing.marginal_ms_at(4, 1);
        for depth in 2..=8 {
            let current = pricing.marginal_ms_at(4, depth);
            assert!(current < previous, "depth {depth}: {current} vs {previous}");
            previous = current;
        }
        assert!(pricing.rows_ms(16) > pricing.rows_ms(8));
        // The contiguous same-slot table is reproduced for a pure C1 chain.
        assert_eq!(expert_delta_u(1, 1), UNION_CONTIG_U[2] - UNION_CONTIG_U[1]);
        assert_eq!(expert_delta_u(2, 2), UNION_CONTIG_U[3] - UNION_CONTIG_U[2]);
        assert_eq!(expert_delta_u(5, 5), UNION_CONTIG_U[6] - UNION_CONTIG_U[5]);
        // Fixed non-MoE cost floors the saturated price.
        assert!(pricing.marginal_ms_at(1000, 1) >= pricing.effective_fixed_ms());
        assert!(pricing.marginal_ms_at(1000, 1) < pricing.marginal_ms_at(4, 1));
        // Invalid fixed values are clamped below the anchor with positive price.
        let too_large = VerifyPricing { row_fixed_ms: 99.0, ..pricing };
        assert!(too_large.effective_fixed_ms() < 2.0);
        assert!((too_large.marginal_ms_at(4, 1) - 2.0).abs() < 1e-12);
        let negative = VerifyPricing { row_fixed_ms: -1.0, ..pricing };
        assert_eq!(negative.effective_fixed_ms(), 0.0);
        let nan = VerifyPricing { row_fixed_ms: f64::NAN, ..pricing };
        assert!(nan.effective_fixed_ms().is_finite() && nan.effective_fixed_ms() > 0.0);
        assert!(pricing.marginal_ms_at(1000, 1) > 0.0);
    }

    #[test]
    fn union_pricing_prices_copy_rows_from_reaching_survival() {
        // Warm base 10 ms, one request: neural p=[0.9,0.8] reaches R=0.72
        // after two rows; copy p=[0.5,0.5] gives gains 0.36 and 0.18.
        // At base 10 the correct cumulative row-2 gain 0.18 does not pay for
        // its row while a non-cumulative 0.36 gain would, so this catches the
        // landing-product bug as well as copy admission/gating/prefix order.
        let mut policy = union_history(2, 2, 0.5, 0.1);
        warm_base(&mut policy, 10.0);
        assert_eq!(policy.plan(&[(1, 2)], 64), [2]);
        policy.refine(1, 2, Some(&[0.9, 0.8]));
        policy.set_copy_plan(1, 2, 2, 4, 5, &[0.5, 0.5]);
        assert_eq!(policy.allocate_priced_union(&[1], 5, 0), vec![(2, 1)]);
        let pending = policy.requests[&1].pending.as_ref().unwrap();
        assert_eq!((pending.granted[NEURAL], pending.granted[COPY], pending.planned[COPY].len()),
            (2, 1, 1));
        // Copy p below DRAFT_CONF_GATE is never admitted.
        let mut gated = union_history(2, 2, 0.5, 0.1);
        warm_base(&mut gated, 10.0);
        gated.plan(&[(1, 2)], 64);
        gated.refine(1, 2, Some(&[0.9, 0.8]));
        gated.set_copy_plan(1, 2, 2, 4, 5, &[0.05, 0.5]);
        assert_eq!(gated.allocate_priced_union(&[1], 5, 0), vec![(2, 0)]);
        // Neural prefix order is preserved under a tight total-row budget.
        let mut prefix = union_history(2, 2, 0.5, 0.1);
        warm_base(&mut prefix, 10.0);
        prefix.plan(&[(1, 2)], 64);
        prefix.refine(1, 2, Some(&[0.9, 0.8]));
        prefix.set_copy_plan(1, 2, 2, 4, 5, &[0.5, 0.5]);
        assert_eq!(prefix.allocate_priced_union(&[1], 2, 0), vec![(1, 0)]);
        prefix.plan(&[(1, 2)], 64);
        prefix.refine(1, 2, Some(&[0.9, 0.8]));
        prefix.set_copy_plan(1, 2, 2, 4, 5, &[0.5, 0.5]);
        assert_eq!(prefix.allocate_priced_union(&[1], 3, 0), vec![(2, 0)]);
    }

    #[test]
    fn union_pricing_high_batch_allocates_no_more_rows_than_power_law_case() {
        let ids: Vec<u64> = (0..8).collect();
        let requests: Vec<(u64, usize)> = ids.iter().map(|&id| (id, 7)).collect();
        let scores = [0.92f32, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68];
        let mut share = priced_history(7, 0.5, 0.1);
        let mut union = union_history(7, 0, 0.5, 0.1);
        warm_base(&mut share, 30.0);
        warm_base(&mut union, 30.0);
        share.begin_round(0, 8);
        union.begin_round(0, 8);
        assert_eq!(share.plan(&requests, 64), vec![7; 8]);
        assert_eq!(union.plan(&requests, 64), vec![7; 8]);
        for &id in &ids {
            share.refine(id, 7, Some(&scores));
            union.refine(id, 7, Some(&scores));
        }
        let fixed_rows = 6;
        let share_rows = share.allocate_priced(&ids, 64, fixed_rows);
        let union_rows = union.allocate_priced(&ids, 64, fixed_rows);
        let share_total = ids.len() + fixed_rows + share_rows.iter().sum::<usize>();
        let union_total = ids.len() + fixed_rows + union_rows.iter().sum::<usize>();
        assert!(union_total <= share_total, "union {union_total} > share {share_total}");
        assert!(union_total <= 64 && share_total <= 64);
        // Fixed forced/prediction rows still consume the batch budget: with no
        // room after anchors + fixed rows, no priced draft is allocated.
        let mut tight = union_history(7, 0, 0.5, 0.1);
        warm_base(&mut tight, 30.0);
        tight.begin_round(0, 8);
        tight.plan(&requests, 64);
        for &id in &ids { tight.refine(id, 7, Some(&scores)); }
        let capped = tight.allocate_priced_union(&ids, ids.len() + fixed_rows, fixed_rows);
        assert!(capped.iter().all(|&(neural, copy)| neural == 0 && copy == 0));
    }

    #[test]
    fn high_confidence_long_run_keeps_its_length() {
        // High neural confidence with a tempting copy row that is high only at
        // copy position 0 (below the confidence gate afterwards). Copy must
        // not start before the neural prefix finishes and strand the remaining
        // high-confidence neural drafts.
        let mut policy = union_history(7, 2, 0.5, 0.1);
        policy.base_ms[0] = 30.0;
        policy.begin_round(0, 1);
        assert_eq!(policy.plan(&[(1, 7)], 64), [7]);
        policy.refine(1, 7, Some(&[0.9; 7]));
        policy.set_copy_plan(1, 3, 7, 35, 64, &[0.99, 0.05]);
        let allocated = policy.allocate_priced_union(&[1], 64, 0);
        assert_eq!(allocated[0].0, 7, "high-confidence neural prefix was truncated: {allocated:?}");
        assert!(allocated[0].0 + allocated[0].1 >= 7);
    }

    #[test]
    fn c8_control_draft_length_is_not_shortened() {
        // Control (unpriced history) keeps 7 drafts for p=0.84 (product 0.84^6
        // > 0.3 plus one explore). Eight concurrent requests run with a
        // 40 ms non-row round base; physically measured rounds are the learned
        // charged row cost plus that base. The learned base must subtract the
        // allocator's charged cost (not the depth-1 canonical total), otherwise
        // the base is underestimated and C8 drafts are shortened.
        let requests: Vec<(u64, usize)> = (0..8).map(|id| (id, 7)).collect();
        let ids: Vec<u64> = (0..8).collect();
        let scores = [0.84f32; 7];
        let mut control = DraftHistory::new(DrafterSpec { block: 7, head: HeadScore::Probability, copy: 0 },
            DraftControl::History);
        control.plan(&requests, 64);
        let control_lens: Vec<usize> = ids.iter().map(|&id| control.refine(id, 7, Some(&scores))).collect();
        assert_eq!(control_lens, vec![7; 8]); // 7 per request = 56 total
        let mut policy = union_history(7, 0, 0.5, 0.1);
        policy.base_ms[0] = 40.0;
        let mut allocated_drafts = 0usize;
        for _ in 0..60 {
            policy.begin_round(0, 8);
            assert_eq!(policy.plan(&requests, 64), vec![7; 8]);
            for &id in &ids { policy.refine(id, 7, Some(&scores)); }
            let rows = policy.allocate_priced_union(&ids, 64, 0);
            let neural: usize = rows.iter().map(|&(neural, copy)| {
                assert_eq!(copy, 0);
                neural
            }).sum();
            allocated_drafts = neural;
            let planned_cost = policy.planned_union_costs.back().expect("union allocation cost").2;
            policy.observe_cost(0, ids.len() + neural, (40.0 + planned_cost) / 1000.0);
        }
        assert!((policy.base_ms[0] - 40.0).abs() < 1e-9,
            "learned base {} did not match the non-row base", policy.base_ms[0]);
        let control_drafts: usize = control_lens.iter().sum();
        assert_eq!(allocated_drafts, control_drafts,
            "C8 control draft length was shortened: {allocated_drafts} < {control_drafts}");
    }

    #[test]
    fn union_pricing_off_is_bit_identical_to_existing_policy() {
        let mut off = DraftHistory::new(DrafterSpec { block: 5, head: HeadScore::Probability, copy: 0 },
            DraftControl::History)
            .with_verify_pricing(true, 2.0, 0.5, 0.1)
            .with_union_pricing(false, 0.5);
        let mut share = priced_history(5, 0.5, 0.1);
        assert!(!off.verify_union_pricing_active());
        assert!(!share.verify_union_pricing_active());
        warm_base(&mut off, 30.0);
        warm_base(&mut share, 30.0);
        let scores = [0.9f32, 0.8, 0.7, 0.5, 0.4];
        off.plan(&[(1, 5)], 64);
        share.plan(&[(1, 5)], 64);
        off.refine(1, 5, Some(&scores));
        share.refine(1, 5, Some(&scores));
        assert_eq!(off.allocate_priced(&[1], 64, 0), [4]);
        assert_eq!(off.allocate_priced(&[1], 64, 0), share.allocate_priced(&[1], 64, 0));
        assert_eq!(off.snapshot()["verify_pricing"]["mode"], "share");
        assert_eq!(share.snapshot()["verify_pricing"]["mode"], "share");
        let active = union_history(5, 0, 0.5, 0.1);
        assert!(active.verify_union_pricing_active());
        assert_eq!(active.snapshot()["verify_pricing"]["mode"], "union");
        assert_eq!(active.snapshot()["verify_pricing"]["fixed_ms"], 0.5);
        // Union pricing requires verify pricing to be enabled.
        let disabled = DraftHistory::new(DrafterSpec { block: 5, head: HeadScore::Probability, copy: 0 },
            DraftControl::History).with_union_pricing(true, 0.5);
        assert!(!disabled.verify_union_pricing_active());
        assert!(disabled.snapshot().get("verify_pricing").is_none());
    }
}

impl DraftHistory {
    #[cfg(test)]
    fn pending_rows(&self, ids: &[u64]) -> usize {
        ids.len() + ids.iter().map(|id| self.requests.get(id)
            .and_then(|request| request.pending.as_ref())
            .map_or(0, |pending| pending.granted[NEURAL])).sum::<usize>()
    }
}
