//! Serving glue for the `history` draft policy (`cuteafd_core::DraftHistory`):
//! the launch configuration, the per-round trace record and the `/v1/stats`
//! snapshot. Every speculating family drives the same five calls; no family
//! holds policy code.
//!
//! A serve loop's round:
//! 1. [`Policy::plan`] before the draft pass: drafts to ask for per request;
//! 2. [`Policy::shape`] after it: each proposal cut to its keep prefix and one
//!    explore, extended by an agreeing history copy, and
//!    fitted to the verify-row budget;
//! 3. [`Policy::observe`] after verification, with what the target accepted.
use super::copy;
use super::length::DraftLength;
use crate::shared::speculation_trace::Trace;
use cuteafd_core::prediction::{PredictionPlan, PredictionRequest};
use cuteafd_core::{DraftControl, DraftHistory, DraftOutcome, DrafterSpec, HeadScore};
use std::sync::{Arc, Mutex, OnceLock};

/// One active request after the draft pass, in verifier order.
pub(crate) struct Proposal<'a> {
    pub id: u64,
    /// The drafter's tokens (empty: not drafted). Cut and extended in place.
    pub tokens: &'a mut Vec<u32>,
    /// Per-token score, in the drafter's declared score format.
    pub head: Option<&'a [f32]>,
    /// Prompt and generated tokens with the round's anchor last, for a history copy.
    pub history: &'a [u32],
    /// Copies continue greedy requests only.
    pub greedy: bool,
}

/// Preplanned copy rows supplied by a runtime proposer (WP-C) for one request
/// this round. Under union pricing they compete with the neural prefix in the
/// joint frontier; `tokens` are verified in order and `probability` is the
/// conditional per-row acceptance estimate used for geometric pricing.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PreplannedCopy {
    pub tokens: Vec<u32>,
    pub probability: f64,
}

#[derive(Clone, Copy, Debug)]
enum PredictionPending {
    /// This round's proposal was the external prediction; `offered` drafts were
    /// shaped before any later grammar/no-speculation truncation.
    Used { band: usize, offered: usize },
    /// Prediction was installed but this round fell back to DSpark (no match,
    /// price backoff, or a zero budget).
    Fallback,
}

pub(crate) struct Policy {
    history: DraftHistory,
    trace: Option<&'static Trace>,
    rounds: u64,
    /// Each live request's committed context after its last observed round,
    /// so a round's band is known when it is planned (`clamped`).
    contexts: std::collections::HashMap<u64, usize>,
    /// Grammar-forced draft runs selected before the draft pass, keyed by
    /// request identity and consumed by this round's shape fit.
    forced_plans: std::collections::HashMap<u64, Vec<u32>>,
    /// Requests whose this-round proposal was a grammar-forced run. Their
    /// rows are charged to the round cost but never taught to history or
    /// prediction pricing, and are never cut by the yield rules.
    forced_pending: std::collections::HashSet<u64>,
    /// External OpenAI `prediction` sources, keyed by request identity.
    predictions: std::collections::HashMap<u64, PredictionRequest>,
    /// This round's chosen prediction proposal per request (before shaping).
    prediction_plans: std::collections::HashMap<u64, PredictionPlan>,
    /// What this round did with an installed prediction, consumed by observe.
    prediction_pending: std::collections::HashMap<u64, PredictionPending>,
    /// Per-request (accepted, rejected) prediction tokens from the last observe.
    last_prediction: Vec<(u64, u64, u64)>,
    /// Preplanned copy rows from a runtime proposer for the current round.
    preplanned_copy: std::collections::HashMap<u64, PreplannedCopy>,
}

impl Policy {
    /// `block` is the drafter's native block; `head` its score source.
    /// Every speculating family verifies agreeing history copies on the shared copy track.
    pub fn new(length: DraftLength, block: usize, head: HeadScore) -> Self {
        let spec = DrafterSpec { block, head, copy: copy::COPY_EXTENSION };
        let history = DraftHistory::new(spec, length.control())
            .with_cut_rule(length.cut_rule())
            .with_verify_pricing(length.verify_pricing_enabled(), length.draft_row_ms(),
                length.draft_row_share(), length.draft_conf_gate())
            .with_union_pricing(length.verify_union_pricing_enabled(), length.draft_row_fixed_ms());
        SPECULATION_ENABLED.store(block > 0 && history.control() != DraftControl::Off,
            std::sync::atomic::Ordering::Relaxed);
        cuteafd_bench::context::set_resolved("draft-mode",
            &length.label_with_active(block, history.verify_pricing_active()));
        tracing::info!(policy = %history.control().label(), block, head = ?head, copy_positions = spec.copy,
            requested_length = ?length.draft_length, "draft policy");
        let policy = Self { history, trace: replay_trace(), rounds: 0, contexts: Default::default(),
            forced_plans: Default::default(), forced_pending: Default::default(),
            predictions: Default::default(), prediction_plans: Default::default(),
            prediction_pending: Default::default(), last_prediction: Vec::new(),
            preplanned_copy: Default::default() };
        policy.publish();
        policy
    }

    /// Install an external `prediction` token sequence for `id`. It never
    /// enters the prompt or KV; only the draft policy's suffix index uses it.
    pub fn install_prediction(&mut self, id: u64, tokens: &[u32]) {
        if tokens.is_empty() {
            self.predictions.remove(&id);
        } else {
            self.predictions.insert(id, PredictionRequest::new(tokens));
        }
    }

    /// Install this round's grammar-forced tokens for `id` before the draft
    /// pass. Empty removes the request from forced planning this round. Returns
    /// whether a non-empty forced run is planned.
    pub fn plan_forced(&mut self, id: u64, tokens: &[u32]) -> bool {
        if tokens.is_empty() {
            self.forced_plans.remove(&id);
            false
        } else {
            self.forced_plans.insert(id, tokens.to_vec());
            true
        }
    }

    /// Supply preplanned copy rows for `id` this round (union-pricing input).
    /// Empty tokens clear the plan.
    pub fn plan_copy(&mut self, id: u64, copy: PreplannedCopy) {
        if copy.tokens.is_empty() {
            self.preplanned_copy.remove(&id);
        } else {
            self.preplanned_copy.insert(id, copy);
        }
    }

    /// Clear any preplanned copy rows for `id` this round.
    pub fn clear_planned_copy(&mut self, id: u64) {
        self.preplanned_copy.remove(&id);
    }

    /// Plan this round's external prediction drafts before the draft pass.
    /// Returns whether a priced prediction proposal will replace DSpark for
    /// `id` this round (allowing the caller to skip the draft pass when every
    /// member has one).
    pub fn plan_prediction(&mut self, id: u64, history: &[u32], room: usize, max_drafts: usize) -> bool {
        self.prediction_pending.remove(&id);
        if self.forced_plans.contains_key(&id) {
            self.prediction_plans.remove(&id);
            return false;
        }
        let Some(state) = self.predictions.get_mut(&id) else {
            self.prediction_plans.remove(&id);
            return false;
        };
        state.sync(history);
        let plan = if self.history.control() == DraftControl::Off {
            None
        } else {
            state.plan(room, max_drafts)
        };
        match plan {
            Some(plan) => { self.prediction_plans.insert(id, plan); true }
            None => { self.prediction_plans.remove(&id); false }
        }
    }

    /// Prediction usage accounting for the last observed round:
    /// `(id, accepted, rejected)`.
    pub fn take_prediction_counts(&mut self) -> Vec<(u64, u64, u64)> {
        std::mem::take(&mut self.last_prediction)
    }

    /// Prediction usage for `id` before the round's `observe` consumes its
    /// pending state: `(accepted, rejected)` draft tokens, or `None` when this
    /// round did not verify a prediction proposal. Reading the pending state
    /// lets the scheduler publish usage before the terminal chunk can race the
    /// response renderer.
    pub fn prediction_usage(&self, id: u64, proposed: usize, accepted: usize) -> Option<(u64, u64)> {
        let PredictionPending::Used { offered, .. } = self.prediction_pending.get(&id)? else { return None; };
        let proposed = proposed.min(*offered);
        if proposed == 0 { return None; }
        let accepted = accepted.min(proposed);
        Some((accepted as u64, (proposed - accepted) as u64))
    }

    pub fn block(&self) -> usize { self.history.spec().block }
    /// History estimate before a neural confidence score exists.
    pub fn probability(&self, id: u64, position: usize) -> f64 { self.history.probability(id, position) }
    /// The most drafted positions one request verifies in a round.
    pub fn max_positions(&self) -> usize { self.history.max_positions() }
    pub fn fixed(&self) -> bool { matches!(self.history.control(), DraftControl::Fixed(_)) }

    /// Drafts to ask the drafter for, per request. `requests` are (identity,
    /// room) in verifier order; `rows` is the round's verify-row budget.
    pub fn plan(&mut self, requests: &[(u64, usize)], rows: usize) -> Vec<usize> {
        // Forced requests verify their grammar run, not dSpark drafts: keep
        // them out of history planning and row reservation. Their indices still
        // receive a zero draft depth in the returned vector.
        let mut depths = vec![0usize; requests.len()];
        let active: Vec<(usize, (u64, usize))> = requests.iter().copied().enumerate()
            .filter(|(_, (id, _))| !self.forced_plans.contains_key(id)).collect();
        let planned: Vec<(u64, usize)> = active.iter().map(|&(_, request)| request).collect();
        if planned.is_empty() { return depths; }
        let known: Vec<usize> = planned.iter().filter_map(|(id, _)| self.contexts.get(id).copied()).collect();
        let context = if known.is_empty() { 0 } else { known.iter().sum::<usize>() / known.len() };
        self.history.begin_round(context, planned.len());
        let planned_depths = self.history.plan(&planned, rows);
        for ((index, _), depth) in active.into_iter().zip(planned_depths) { depths[index] = depth; }
        depths
    }

    /// Fit every proposal to its plan under `rows` verify rows. `proposals`
    /// cover every active request in verifier order. Returns how many of each
    /// request's tokens are the drafter's own; the rest are a history copy.
    pub fn shape(&mut self, proposals: &mut [Proposal<'_>], rows: usize) -> Vec<usize> {
        self.shape_with_padding(proposals, rows, None, |_| None)
    }

    /// [`Self::shape`] with a per-sequence row cap and the verifier's padded
    /// shapes. `per_sequence` counts the anchor, so a request keeps at most
    /// `per_sequence - 1` drafted plus copied tokens; the cap applies to the
    /// drafter's tokens and the copy extension before the `rows` budget fit.
    /// `None` leaves only the batched `rows` budget.
    pub fn shape_with_padding(&mut self, proposals: &mut [Proposal<'_>], rows: usize,
        per_sequence: Option<usize>, bucket: impl Fn(usize) -> Option<usize>) -> Vec<usize> {
        let most = drafts_per_sequence(per_sequence);
        let ids: Vec<u64> = proposals.iter().map(|proposal| proposal.id).collect();
        let budget = rows.saturating_sub(proposals.len());
        for proposal in proposals.iter() { self.forced_pending.remove(&proposal.id); }
        let preplanned: Vec<Option<PreplannedCopy>> = proposals.iter()
            .map(|proposal| self.preplanned_copy.remove(&proposal.id)).collect();

        // Grammar-forced runs are certain acceptance: allocate them first,
        // never rejected by the history cut or the prediction yield rule, but
        // charged against the physical verify-row budget they consume.
        let mut forced: Vec<Option<Vec<u32>>> = proposals.iter().map(|proposal| {
            self.forced_plans.remove(&proposal.id).map(|mut tokens| {
                tokens.truncate(most);
                tokens
            })
        }).collect();
        let wanted: Vec<usize> = forced.iter().map(|run| run.as_ref().map_or(0, Vec::len)).collect();
        let granted_forced = super::forced::allocate(&wanted, budget);
        for (run, grant) in forced.iter_mut().zip(&granted_forced) {
            if let Some(tokens) = run { tokens.truncate(*grant); }
        }
        let forced_rows: usize = forced.iter().map(|run| run.as_ref().map_or(0, Vec::len)).sum();

        // External prediction proposals are selected before the draft pass and
        // override the dSpark proposal for their request after the row fit. A
        // forced proposal owns its request's rows: discard any prediction plan
        // it might have had and leave prediction state untouched this round.
        let mut predicted: Vec<Option<PredictionPlan>> = proposals.iter().zip(&forced).map(|(proposal, run)| {
            if run.is_some() {
                self.prediction_plans.remove(&proposal.id);
                self.prediction_pending.remove(&proposal.id);
                None
            } else {
                self.prediction_plans.remove(&proposal.id).map(|mut plan| {
                    plan.tokens.truncate(most);
                    plan
                })
            }
        }).collect();
        let prediction_budget = budget.saturating_sub(forced_rows);
        let mut prediction_rows: usize = predicted.iter().map(|p| p.as_ref().map_or(0, |p| p.tokens.len())).sum();
        if prediction_rows > prediction_budget {
            // Same highest-probability prefix allocation as history settle.
            let wanted: Vec<usize> = predicted.iter().map(|p| p.as_ref().map_or(0, |p| p.tokens.len())).collect();
            let mut granted = vec![0usize; predicted.len()];
            for _ in 0..prediction_budget {
                let next = (0..predicted.len())
                    .filter(|&i| predicted[i].is_some() && granted[i] < wanted[i])
                    .max_by(|&a, &b| {
                        let pa = predicted[a].as_ref().unwrap().probability;
                        let pb = predicted[b].as_ref().unwrap().probability;
                        pa.total_cmp(&pb)
                            .then_with(|| granted[b].cmp(&granted[a]))
                            .then_with(|| ids[b].cmp(&ids[a]))
                    });
                let Some(next) = next else { break; };
                granted[next] += 1;
            }
            for i in 0..predicted.len() {
                let empty = predicted[i].as_mut().is_some_and(|plan| {
                    plan.tokens.truncate(granted[i]);
                    plan.tokens.is_empty()
                });
                if empty { predicted[i] = None; }
            }
            prediction_rows = predicted.iter().map(|p| p.as_ref().map_or(0, |p| p.tokens.len())).sum();
        }
        let fixed_rows = forced_rows + prediction_rows;
        let history_rows = rows.saturating_sub(fixed_rows);
        let priced = self.history.verify_pricing_active();
        let union_priced = self.history.verify_union_pricing_active();
        let mut neural = Vec::with_capacity(proposals.len());
        let mut union_settled: Option<Vec<usize>> = None;
        if priced {
            // Calibrate the confidence head at every drafted position, then
            // choose every request's prefix together against the batch row
            // price before extending agreeing history copies.
            for ((proposal, run), plan) in proposals.iter_mut().zip(&forced).zip(predicted.iter()) {
                if run.is_some() || plan.is_some() {
                    self.history.suppress(proposal.id);
                    neural.push(0);
                    continue;
                }
                self.history.refine(proposal.id, proposal.tokens.len().min(most), proposal.head);
                neural.push(0);
            }
            if union_priced {
                // Price copy rows jointly with neural rows: a preplanned copy
                // proposal or the agreeing history copy window is configured on
                // the pending plan before the frontier allocation.
                for (i, proposal) in proposals.iter().enumerate() {
                    if forced[i].is_some() || predicted[i].is_some() { continue; }
                    if let Some(copy) = preplanned[i].as_ref() {
                        let count = copy.tokens.len().min(most);
                        let probability = if copy.probability.is_finite() {
                            copy.probability.clamp(0.0, 1.0)
                        } else { 0.0 };
                        let probabilities = vec![probability; count];
                        self.history.set_copy_plan(proposal.id, 0, 0, count, most, &probabilities);
                    } else {
                        let drafted = proposal.tokens.len().min(most);
                        let mut configured = false;
                        if self.history.spec().copy > 0 && proposal.greedy
                            && drafted >= copy::MIN_DRAFT_AGREEMENT {
                            let (start, suffix, copy_tokens) = copy::trace_window(
                                proposal.history, drafted.saturating_add(copy::COPY_EXTENSION));
                            if start.is_some() && !copy_tokens.is_empty() {
                                let agreement = proposal.tokens.iter().take(drafted)
                                    .zip(copy_tokens.iter()).take_while(|(a, b)| a == b).count();
                                let min_neural = copy::MIN_DRAFT_AGREEMENT
                                    .max(copy::MIN_ANCHORED_MATCH.saturating_sub(suffix));
                                let max_neural = agreement.min(drafted)
                                    .min(copy_tokens.len().saturating_sub(1));
                                if min_neural <= max_neural {
                                    self.history.set_copy_plan(proposal.id, min_neural, max_neural,
                                        copy_tokens.len(), most, &[]);
                                    configured = true;
                                }
                            }
                        }
                        if !configured { self.history.clear_copy_plan(proposal.id); }
                    }
                }
                let allocated = self.history.allocate_priced_union(&ids, rows, fixed_rows);
                let mut settled = vec![0usize; proposals.len()];
                for (i, ((proposal, run), plan)) in proposals.iter_mut().zip(&forced).zip(predicted.iter()).enumerate() {
                    if run.is_some() || plan.is_some() { continue; }
                    let (neural_rows, copy_rows) = allocated[i];
                    let kept = neural_rows.min(most).min(proposal.tokens.len());
                    proposal.tokens.truncate(kept);
                    if copy_rows > 0 {
                        if let Some(copy) = preplanned[i].as_ref() {
                            let take = copy_rows.min(copy.tokens.len());
                            proposal.tokens.extend_from_slice(&copy.tokens[..take]);
                            debug_assert_eq!(take, copy_rows, "preplanned copy grant exceeds tokens");
                        } else if let Some(tail) = copy::continuation(
                            proposal.history, proposal.tokens, proposal.greedy) {
                            let take = copy_rows.min(tail.len());
                            proposal.tokens.extend_from_slice(&tail[..take]);
                            debug_assert_eq!(take, copy_rows, "history copy grant exceeds continuation");
                        }
                    }
                    settled[i] = proposal.tokens.len();
                    neural[i] = kept;
                }
                union_settled = Some(settled);
            } else {
                let allocated = self.history.allocate_priced(&ids, rows, fixed_rows);
                for (i, ((proposal, run), plan)) in proposals.iter_mut().zip(&forced).zip(predicted.iter()).enumerate() {
                    if run.is_some() || plan.is_some() { continue; }
                    let kept = allocated[i].min(most);
                    proposal.tokens.truncate(kept);
                    let room = most.saturating_sub(kept);
                    if kept > 0 && room > 0 && self.history.spec().copy > 0 {
                        if let Some(tail) = copy::continuation(proposal.history, proposal.tokens, proposal.greedy) {
                            let extension = self.history.extend_copy(proposal.id, tail.len().min(room));
                            proposal.tokens.extend_from_slice(&tail[..extension]);
                        }
                    }
                    neural[i] = kept;
                }
            }
        } else {
            for ((proposal, run), plan) in proposals.iter_mut().zip(&forced).zip(predicted.iter()) {
                if run.is_some() || plan.is_some() {
                    self.history.suppress(proposal.id);
                    neural.push(0);
                    continue;
                }
                let kept = self.history.refine(proposal.id, proposal.tokens.len().min(most), proposal.head);
                proposal.tokens.truncate(kept);
                let room = most.saturating_sub(kept);
                if kept > 0 && room > 0 && self.history.spec().copy > 0 {
                    if let Some(tail) = copy::continuation(proposal.history, proposal.tokens, proposal.greedy) {
                        let extension = self.history.extend_copy(proposal.id, tail.len().min(room));
                        proposal.tokens.extend_from_slice(&tail[..extension]);
                    }
                }
                neural.push(kept);
            }
        }
        let settled = if let Some(settled) = union_settled {
            settled
        } else if priced {
            self.history.settle_copy(&ids, history_rows)
        } else {
            self.history.settle_with_padding(&ids, history_rows,
                |history_total| bucket(history_total + forced_rows + prediction_rows))
        };
        for (i, proposal) in proposals.iter_mut().enumerate() {
            if let Some(tokens) = &forced[i] {
                proposal.tokens.clear();
                proposal.tokens.extend_from_slice(tokens);
                neural[i] = 0;
                self.forced_pending.insert(proposal.id);
                super::forced::record(tokens.len(), usize::from(!tokens.is_empty()));
            } else if let Some(plan) = &predicted[i] {
                proposal.tokens.clear();
                proposal.tokens.extend_from_slice(&plan.tokens);
                neural[i] = 0;
                self.prediction_pending.insert(proposal.id,
                    PredictionPending::Used { band: plan.band, offered: plan.tokens.len() });
            } else {
                proposal.tokens.truncate(settled[i]);
                neural[i] = neural[i].min(proposal.tokens.len());
                if self.predictions.contains_key(&proposal.id) {
                    self.prediction_pending.insert(proposal.id, PredictionPending::Fallback);
                }
            }
            debug_assert!(proposal.tokens.len() <= most, "verify rows exceed the per-sequence cap");
        }
        neural
    }

    /// Learn from one verified round and record it.
    pub fn observe(&mut self, outcomes: &[DraftOutcome]) { self.observe_timed(outcomes, None); }

    /// [`Self::observe`] with the round's measured host timing, which the
    /// trace record carries alongside the policy's view (no extra timers).
    pub fn observe_timed(&mut self, outcomes: &[DraftOutcome], timing: Option<RoundTiming>) {
        if let Some(timing) = &timing {
            let rows: usize = outcomes.iter().map(|o| o.proposed + 1).sum();
            let context = if timing.context.is_empty() { 0 } else { timing.context.iter().sum::<usize>() / timing.context.len() };
            self.history.observe_cost(context, rows, timing.round_us as f64 / 1e6);
            for (outcome, &start) in outcomes.iter().zip(&timing.context) {
                self.contexts.insert(outcome.id, start + outcome.accepted + 1);
            }
        }
        let mut history_outcomes = Vec::with_capacity(outcomes.len());
        let mut prediction_counts = Vec::new();
        for outcome in outcomes {
            // Forced grammar rows are charged to observe_cost above and their
            // request context advances, but they are neither dSpark drafts nor
            // prediction copies: never teach the history/prediction pricing or
            // record them as fallbacks.
            if self.forced_pending.remove(&outcome.id) { continue; }
            if let Some(state) = self.predictions.get_mut(&outcome.id) {
                match self.prediction_pending.remove(&outcome.id).unwrap_or(PredictionPending::Fallback) {
                    PredictionPending::Used { band, offered } => {
                        let proposed = outcome.proposed.min(offered);
                        let accepted = outcome.accepted.min(proposed);
                        if proposed == 0 {
                            state.observe_fallback(0);
                        } else {
                            state.observe_prediction(band, proposed, accepted);
                            prediction_counts.push((outcome.id, accepted as u64, (proposed - accepted) as u64));
                        }
                    }
                    PredictionPending::Fallback => {
                        state.observe_fallback(outcome.accepted);
                        history_outcomes.push(*outcome);
                    }
                }
            } else {
                history_outcomes.push(*outcome);
            }
        }
        self.last_prediction = prediction_counts;
        let record = if history_outcomes.is_empty() { None }
            else { self.history.observe(&history_outcomes, self.trace.is_some()) };
        let timing = timing.filter(|_| self.trace.is_some());
        if let (Some(trace), Some(mut record)) = (self.trace, record) {
            attach_request_ids(&mut record);
            if let Err(error) = trace.write(RoundRecord { r#type: "draft_round", round: self.rounds, timing,
                draft: record }) {
                tracing::warn!(%error, "draft round trace failed");
            }
        }
        self.rounds += 1;
        if self.rounds % PUBLISH_ROUNDS == 0 { self.publish(); }
    }

    pub fn release(&mut self, id: u64) {
        self.history.release(id);
        self.contexts.remove(&id);
        self.forced_plans.remove(&id);
        self.forced_pending.remove(&id);
        self.predictions.remove(&id);
        self.prediction_plans.remove(&id);
        self.prediction_pending.remove(&id);
        self.preplanned_copy.remove(&id);
    }

    fn publish(&self) {
        if let Ok(mut slot) = SNAPSHOT.lock() { *slot = Some(Arc::new(self.history.snapshot())); }
    }
}

/// Which drafter score readbacks a serve loop turns on: per-token scores whenever
/// the policy keys on them (`history`) or a speculation trace records them (a
/// fixed `DRAFT_LENGTH` trace carries the same scores), and the selector feature
/// vector only for the trace. Returns `(traced, scored)` for `set_selector_readback`.
pub(crate) fn score_readback(control: DraftControl) -> (bool, bool) {
    readback_for(control, replay_trace().is_some())
}

fn readback_for(control: DraftControl, traced: bool) -> (bool, bool) {
    (traced, control == DraftControl::History || traced)
}

static SPECULATION_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn speculation_enabled() -> bool {
    SPECULATION_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

// Numeric tickets stay engine-local; HTTP ids join response usage to this trace.
static REQUEST_IDS: Mutex<Option<std::collections::HashMap<u64, String>>> = Mutex::new(None);

pub(crate) fn register_request(id: u64, request_id: &str) {
    if replay_trace().is_some() {
        if let Ok(mut ids) = REQUEST_IDS.lock() {
            ids.get_or_insert_with(Default::default).insert(id, request_id.to_owned());
        }
    }
}

pub(crate) fn unregister_request(id: u64) {
    if let Ok(mut ids) = REQUEST_IDS.lock() {
        if let Some(ids) = ids.as_mut() { ids.remove(&id); }
    }
}

fn attach_request_ids(record: &mut cuteafd_core::RoundTrace) {
    if let Ok(ids) = REQUEST_IDS.lock() {
        if let Some(ids) = ids.as_ref() {
            for request in &mut record.requests { request.request_id = ids.get(&request.id).cloned(); }
        }
    }
}

/// One `SPECULATION_TRACE` line per observed round: the policy, the running
/// short-round share and explore counts, and per request every planned position
/// with its per-token score, history counts, exploration and target outcome.
#[derive(serde::Serialize)]
struct RoundRecord {
    r#type: &'static str,
    round: u64,
    #[serde(flatten)]
    timing: Option<RoundTiming>,
    #[serde(flatten)]
    draft: cuteafd_core::RoundTrace,
}

/// A verify round's host-clock times, as the serve loop already measures
/// them for its console round: `round_us` from the round's start to the
/// policy observe, `draft_us` the draft pass and `verify_us` the verify step.
/// `context` is each request's committed length before the round, in the
/// same order as the observed outcomes.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct RoundTiming {
    pub lane: usize,
    pub round_us: u64,
    pub draft_us: u64,
    pub verify_us: u64,
    pub context: Vec<usize>,
}

impl RoundTiming {
    /// Times from seconds and a round start, as the serve loops hold them.
    pub fn since(lane: usize, started: std::time::Instant, draft_s: f64, verify_s: f64,
        context: Vec<usize>) -> Self {
        let us = |s: f64| (s.max(0.) * 1e6) as u64;
        Self { lane, round_us: started.elapsed().as_micros() as u64, draft_us: us(draft_s), verify_us: us(verify_s),
            context }
    }
}

/// The stats view may lag the policy by this many rounds.
const PUBLISH_ROUNDS: u64 = 32;
static SNAPSHOT: Mutex<Option<Arc<serde_json::Value>>> = Mutex::new(None);

/// The latest published policy state for the serving `stats` payload.
pub(crate) fn snapshot() -> serde_json::Value {
    trace_snapshot().0.as_deref().cloned().unwrap_or(serde_json::Value::Null)
}

/// Cheap owned view for asynchronous trace serialization.
pub(crate) struct TraceSnapshot(Option<Arc<serde_json::Value>>);
impl serde::Serialize for TraceSnapshot {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_deref().serialize(serializer)
    }
}
pub(crate) fn trace_snapshot() -> TraceSnapshot {
    TraceSnapshot(SNAPSHOT.lock().ok().and_then(|slot| slot.clone()))
}

/// The `SPECULATION_TRACE` file, shared with each family's own round records.
pub(crate) fn replay_trace() -> Option<&'static Trace> {
    static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
    TRACE.get_or_init(|| match Trace::open() {
        Ok(trace) => trace,
        Err(error) => { tracing::warn!(%error, "draft round trace open failed"); None }
    }).as_ref()
}

/// Drafted plus copied tokens one request may verify under a per-sequence
/// row cap that counts its anchor; `None` is unlimited.
pub(crate) fn drafts_per_sequence(per_sequence: Option<usize>) -> usize {
    per_sequence.map_or(usize::MAX, |rows| rows.saturating_sub(1))
}

/// One request's verified round. `rows` is the verifier rows executed and
/// `accepted` the accepted inputs, both with the anchor; `censored` when
/// verification stopped for a reason other than a miss.
pub(crate) fn outcome(id: u64, rows: usize, accepted: usize, censored: bool) -> DraftOutcome {
    DraftOutcome { id, proposed: rows.saturating_sub(1), accepted: accepted.saturating_sub(1), censored }
}

/// Whether a finished request stopped without the target judging its next
/// draft: it ended on its last verified row, or on a token the next draft
/// also proposed. A terminal token that disagrees with the draft is a miss.
pub(crate) fn finish_censored(finished: bool, committed: usize, rows: &[u32], last: Option<u32>) -> bool {
    finished && !rows.get(committed).is_some_and(|next| Some(*next) != last)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length(fixed: Option<usize>) -> DraftLength { DraftLength { draft_length: fixed, ..Default::default() } }

    /// History whose last eight tokens repeat an earlier stretch followed by 100, 101, ...
    fn repeating(suffix: usize) -> Vec<u32> {
        let mut history: Vec<u32> = (0..8).collect();
        history.extend(100..140);
        history.extend(50..60);
        history.extend((8 - suffix) as u32..8);
        history
    }

    #[test]
    fn shape_cuts_to_the_plan_extends_agreeing_copies_and_fits_the_budget() {
        let mut policy = Policy::new(length(None), 4, HeadScore::None);
        let history = repeating(8);
        assert_eq!(policy.plan(&[(1, 40), (2, 40)], 64), [4, 4]);
        let (mut agreeing, mut differing) = (vec![100, 101, 102, 103], vec![100, 101, 7, 103]);
        let neural = policy.shape(&mut [
            Proposal { id: 1, tokens: &mut agreeing, head: None, history: &history, greedy: true },
            Proposal { id: 2, tokens: &mut differing, head: None, history: &history, greedy: true }], 64);
        // A cold copy track verifies one explored position.
        assert_eq!((neural, agreeing.as_slice(), differing.len()), (vec![4, 4], &[100, 101, 102, 103, 104][..], 4));
        policy.observe(&[outcome(1, 6, 6, false), outcome(2, 5, 3, false)]);
        // The .3 stop keeps both native blocks after one round. Sampled requests
        // never copy; the later budget still prioritizes the agreeing request.
        assert_eq!(policy.plan(&[(1, 40), (2, 40)], 64), [4, 4]);
        let (mut first, mut second) = (vec![100, 101, 102, 103], vec![100, 101, 7]);
        let neural = policy.shape(&mut [
            Proposal { id: 1, tokens: &mut first, head: None, history: &history, greedy: false },
            Proposal { id: 2, tokens: &mut second, head: None, history: &history, greedy: true }], 7);
        assert_eq!((neural, first.len(), second.len()), (vec![3, 2], 3, 2));
    }

    /// One agreeing request with a 7-token block and a long history copy.
    fn copy_round(per_sequence: Option<usize>, room: usize, rows: usize) -> (Vec<usize>, Vec<u32>) {
        copy_round_scored(HeadScore::None, per_sequence, room, rows)
    }

    /// `copy_round` with a drafter score source; `Probability` (ERNIE's dSpark)
    /// takes the scored refine and `settle_with_padding` paths.
    fn copy_round_scored(head: HeadScore, per_sequence: Option<usize>, room: usize, rows: usize) -> (Vec<usize>, Vec<u32>) {
        let scores = [0.999f32; 7];
        let score = |tokens: &[u32]| (head != HeadScore::None).then(|| &scores[..tokens.len().min(7)]);
        let mut policy = Policy::new(length(None), 7, head);
        let mut history: Vec<u32> = (0..8).collect();
        history.extend(100..160);
        history.extend(50..60);
        history.extend(0..8);
        assert_eq!(policy.plan(&[(1, room)], rows), [7]);
        let mut tokens: Vec<u32> = (100..107).collect();
        // Warm the copy track so it keeps more than its cold explore.
        for _ in 0..8 {
            let mut warm = tokens.clone();
            let head = score(&warm);
            let shaped = policy.shape_with_padding(&mut [Proposal { id: 1, tokens: &mut warm, head,
                history: &history, greedy: true }], rows, per_sequence, |_| None);
            policy.observe(&[outcome(1, warm.len() + 1, warm.len() + 1, false)]);
            if head.is_none() { assert_eq!(shaped, [7]); }
            policy.plan(&[(1, room)], rows);
        }
        let head = score(&tokens);
        let neural = policy.shape_with_padding(&mut [Proposal { id: 1, tokens: &mut tokens, head,
            history: &history, greedy: true }], rows, per_sequence, |_| None);
        (neural, tokens)
    }

    #[test]
    fn a_per_sequence_cap_bounds_the_copy_extension_and_none_leaves_it_unchanged() {
        // Uncapped: the copy extends the 7 drafts past one ERNIE wave (anchor + 7 = 8 rows).
        let (neural, tokens) = copy_round(None, 56, 64);
        assert_eq!(neural, [7]);
        assert!(tokens.len() + 1 > 8, "uncapped copy rows {}", tokens.len() + 1);
        assert_eq!(&tokens[..7], &(100..107).collect::<Vec<u32>>()[..]);
        // Capped at 8 rows (the scheduler also caps the plan's room): 7 tokens, no copy.
        let (neural, tokens) = copy_round(Some(8), drafts_per_sequence(Some(8)), 64);
        assert_eq!((neural, tokens.len() + 1), (vec![7], 8));
        // A cap above the drafts keeps the copy up to the cap, before the budget fit.
        let (neural, tokens) = copy_round(Some(12), drafts_per_sequence(Some(12)), 64);
        assert_eq!((neural, tokens.len() + 1), (vec![7], 12));
        assert_eq!(tokens, (100..111).collect::<Vec<u32>>());
        // The policy-side cap holds even if a caller passes the uncapped room.
        let (_, tokens) = copy_round(Some(8), 56, 64);
        assert_eq!(tokens.len() + 1, 8);
        assert_eq!((drafts_per_sequence(None), drafts_per_sequence(Some(1))), (usize::MAX, 0));
        // The scored path ERNIE's dSpark takes (probability head, scored settle_with_padding).
        let (_, uncapped) = copy_round_scored(HeadScore::Probability, None, 56, 64);
        let (_, capped) = copy_round_scored(HeadScore::Probability, Some(8), drafts_per_sequence(Some(8)), 64);
        eprintln!("probability head: uncapped rows {}, capped rows {}", uncapped.len() + 1, capped.len() + 1);
        assert!(uncapped.len() + 1 > 8, "scored uncapped copy rows {}", uncapped.len() + 1);
        assert_eq!(capped.len() + 1, 8);
        assert_eq!(capped, (100..107).collect::<Vec<u32>>());
    }

    #[test]
    fn fixed_length_and_off_come_from_the_launch_configuration() {
        let (mut fixed, settings) = cuteafd_bench::context::capture_resolved(||
            Policy::new(length(Some(9)), 7, HeadScore::Logit));
        assert!(fixed.fixed() && fixed.max_positions() == 7);
        assert!(settings.0.iter().any(|(name, value)| name == "draft-mode" && value == "fixed 7"));
        assert_eq!(fixed.plan(&[(1, 40)], 64), [7]);
        let mut off = Policy::new(DraftLength { draft_policy: super::super::length::DraftPolicyChoice::Off,
            ..Default::default() }, 7, HeadScore::None);
        assert_eq!((off.plan(&[(1, 40)], 64), off.max_positions()), (vec![0], 0));
    }

    #[test]
    fn the_round_record_is_flat_and_carries_positions_and_the_short_share() {
        let mut core = DraftHistory::new(DrafterSpec { block: 3, head: HeadScore::Probability, copy: 0 },
            cuteafd_core::DraftControl::History);
        core.plan(&[(7, 3)], 64);
        core.refine(7, 3, Some(&[0.9, 0.8, 0.1]));
        let draft = core.observe(&[outcome(7, 4, 2, false)], true).unwrap();
        let value = serde_json::to_value(RoundRecord { r#type: "draft_round", round: 0, timing: None, draft }).unwrap();
        assert_eq!((value["type"].as_str(), value["policy"].as_str(), value["block"].as_u64()),
            (Some("draft_round"), Some("history"), Some(3)));
        assert_eq!((value["rounds"].as_u64(), value["short_rounds"].as_u64(), value["short_share"].as_f64()),
            (Some(1), Some(0), Some(0.)));
        let request = &value["requests"][0];
        assert_eq!((request["id"].as_u64(), request["proposed"].as_u64(), request["accepted_drafts"].as_u64()),
            (Some(7), Some(3), Some(1)));
        let position = &request["positions"][1];
        for field in ["p", "score", "accepted", "reached", "server", "server_reached", "explore", "head", "calibrated", "outcome"] {
            assert!(position.get(field).is_some(), "{field}");
        }
        assert_eq!((position["head"].as_f64().map(|x| (x * 10.).round()), position["outcome"].as_bool()), (Some(8.), Some(false)));
    }

    #[test]
    fn round_requests_join_response_usage_by_http_id_and_retirement_removes_it() {
        let id = u64::MAX - 2443;
        REQUEST_IDS.lock().unwrap().get_or_insert_with(Default::default)
            .insert(id, "http-history-request".to_owned());
        let mut core = DraftHistory::new(DrafterSpec { block: 3, head: HeadScore::None, copy: 0 },
            DraftControl::History);
        core.plan(&[(id, 3)], 64);
        let mut record = core.observe(&[outcome(id, 4, 2, false)], true).unwrap();
        attach_request_ids(&mut record);
        let value = serde_json::to_value(RoundRecord { r#type: "draft_round", round: 0, timing: None,
            draft: record.clone() }).unwrap();
        assert_eq!(value["requests"][0]["id"], id);
        assert_eq!(value["requests"][0]["request_id"], "http-history-request");
        unregister_request(id);
        attach_request_ids(&mut record);
        assert!(record.requests[0].request_id.is_none());
    }

    #[test]
    fn a_timed_round_record_carries_lane_times_and_context_and_an_untimed_one_none() {
        let mut core = DraftHistory::new(DrafterSpec { block: 3, head: HeadScore::None, copy: 0 },
            cuteafd_core::DraftControl::Fixed(3));
        core.plan(&[(7, 3), (8, 3)], 64);
        let draft = core.observe(&[outcome(7, 4, 2, false), outcome(8, 4, 4, false)], true).unwrap();
        let timing = RoundTiming { lane: 1, round_us: 9000, draft_us: 1500, verify_us: 7000, context: vec![4096, 131072] };
        let value = serde_json::to_value(RoundRecord { r#type: "draft_round", round: 3, timing: Some(timing),
            draft: draft.clone() }).unwrap();
        assert_eq!((value["lane"].as_u64(), value["round_us"].as_u64(), value["draft_us"].as_u64(),
            value["verify_us"].as_u64()), (Some(1), Some(9000), Some(1500), Some(7000)));
        assert_eq!(value["context"], serde_json::json!([4096, 131072]));
        assert_eq!(value["requests"].as_array().map(Vec::len), Some(2));
        let untimed = serde_json::to_value(RoundRecord { r#type: "draft_round", round: 3, timing: None, draft }).unwrap();
        for field in ["lane", "round_us", "draft_us", "verify_us", "context"] { assert!(untimed.get(field).is_none(), "{field}"); }
        let since = RoundTiming::since(0, std::time::Instant::now(), 0.0015, -1., vec![7]);
        assert_eq!((since.draft_us, since.verify_us, since.context), (1500, 0, vec![7]));
    }

    #[test]
    fn clamped_policy_learns_round_cost_and_plans_each_round_at_its_band() {
        use super::super::length::DraftPolicyChoice;
        let length = DraftLength { draft_policy: DraftPolicyChoice::Clamped, ..Default::default() };
        let mut policy = Policy::new(length, 4, HeadScore::Probability);
        assert_eq!(policy.history.cut_rule(), cuteafd_core::CutRule::Clamped);
        // Rounds at 40K context: 10 ms + 2 ms/row, eight requests at 1 or 4 drafts each.
        for round in 0..64 {
            let drafts = if round % 2 == 0 { 0 } else { 3 };
            let ids: Vec<(u64, usize)> = (0..8).map(|id| (id, 4)).collect();
            policy.plan(&ids, 64);
            let outcomes: Vec<_> = (0..8).map(|id| outcome(id, drafts + 1, 1, false)).collect();
            let rows = 8 * (drafts + 1);
            let timing = RoundTiming { lane: 0, round_us: (10_000 + 2_000 * rows) as u64, draft_us: 0,
                verify_us: 0, context: vec![40_000 + round; 8] };
            policy.observe_timed(&outcomes, Some(timing));
        }
        // Each request's next context is its committed length plus what it accepted.
        assert_eq!(policy.contexts[&0], 40_000 + 63 + 1);
        // N = 10 ms, e = 2 ms/row: at C8 x = 0.625, 3.4 / 1.625 clamps to HI.
        policy.plan(&(0..8).map(|id| (id, 4)).collect::<Vec<_>>(), 64);
        assert_eq!(policy.history.round_cut(), cuteafd_core::clamped::HI);
        // A short-context round is in another, still-cold band: the history cut.
        policy.contexts.clear();
        policy.plan(&[(99, 4)], 64);
        assert_eq!(policy.history.round_cut(), cuteafd_core::KEEP_CUT);
        policy.release(0);
        assert!(!policy.contexts.contains_key(&0));
    }

    #[test]
    fn every_family_feeds_its_round_time_to_the_policy() {
        for (family, source, call) in [
            ("shared scheduler", include_str!("../qwen/scheduler.rs"), "round_us: cycle.elapsed().as_micros() as u64"),
            ("GLM 5.3", include_str!("../../families/glm5/serve.rs"), "policy.observe_timed(&outcomes, Some(history::RoundTiming::since("),
            ("GLM Flash", include_str!("../../families/glm5_flash/serve.rs"), "policy.observe_timed(&outcomes, Some(history::RoundTiming::since("),
            ("MiMo", include_str!("../../families/mimo_v2/serve.rs"), "policy.observe_timed(&outcomes, Some(history::RoundTiming::since("),
            ("DeepSeek V4", include_str!("../../families/deepseek_v4/serve.rs"), "round_us: round_started.elapsed().as_micros() as u64"),
            ("V4.1", include_str!("../../families/deepseek_v41/v41_native_serve/scheduler.rs"), "draft.observe_round(&requests, Some(timing()));"),
        ] {
            assert!(source.contains(call), "{family}");
            assert!(!source.contains("policy.observe(&outcomes)") && !source.contains("shared.observe(&outcomes)"), "{family} untimed observe");
        }
    }

    #[test]
    fn scores_are_read_back_for_the_history_policy_or_any_trace() {
        // Untraced: exactly as before, scores only when `history` keys on them.
        assert_eq!(readback_for(DraftControl::History, false), (false, true));
        assert_eq!(readback_for(DraftControl::Fixed(7), false), (false, false));
        assert_eq!(readback_for(DraftControl::Off, false), (false, false));
        // A trace records the scores under every control, fixed-length runs included.
        assert_eq!(readback_for(DraftControl::History, true), (true, true));
        assert_eq!(readback_for(DraftControl::Fixed(7), true), (true, true));
        // Every family configures readback through this one helper.
        for source in [include_str!("../qwen/scheduler.rs"), include_str!("../../families/glm5/serve.rs"),
            include_str!("../../families/glm5_flash/serve.rs"), include_str!("../../families/mimo_v2/serve.rs")] {
            assert!(source.contains("history::score_readback("));
            assert!(!source.contains("set_selector_readback(trace.is_some(), policy.length.control() == "));
        }
        assert!(!include_str!("../qwen/scheduler.rs").contains("configure_draft_scores(length.control() =="));
    }

    #[test]
    fn outcomes_drop_the_anchor_and_terminal_agreement_is_censored() {
        assert_eq!(outcome(3, 6, 3, false), DraftOutcome { id: 3, proposed: 5, accepted: 2, censored: false });
        assert_eq!(outcome(3, 1, 1, true), DraftOutcome { id: 3, proposed: 0, accepted: 0, censored: true });
        let rows = [10, 11, 12, 13];
        assert!(!finish_censored(false, 2, &rows, Some(12)));
        assert!(!finish_censored(true, 2, &rows, Some(99)));
        assert!(finish_censored(true, 2, &rows, Some(12)));
        assert!(finish_censored(true, 4, &rows, Some(99)));
    }

    #[test]
    fn history_copy_drafting_has_no_per_family_switch() {
        let scheduler = include_str!("../qwen/scheduler.rs");
        assert!(!scheduler.contains("fn draft_copies"), "shared scheduler must not expose a per-family copy switch");
        assert!(scheduler.contains("Policy::new(length, width, engine.draft_head_kind())"));
        let policy = Policy::new(length(None), 7, HeadScore::CandidateProbability);
        assert_eq!(policy.history.spec().copy, copy::COPY_EXTENSION);
    }

    #[test]
    fn prediction_overrides_dspark_shape_works_without_a_plan_and_accounts_usage() {
        let prediction: Vec<u32> = (2000..2060).collect();
        let prompt: Vec<u32> = (1000..1040).collect();
        let mut history = prompt.clone();
        history.extend_from_slice(&prediction[..8]);
        let mut policy = Policy::new(length(None), 7, HeadScore::None);
        policy.install_prediction(1, &prediction);
        // COPY_FIRST skips the dSpark plan entirely when every member is predicted.
        assert!(policy.plan_prediction(1, &history, 40, 39));
        let mut tokens = vec![999];
        let neural = policy.shape(&mut [Proposal { id: 1, tokens: &mut tokens, head: None,
            history: &history, greedy: false }], 64);
        assert_eq!(neural, vec![0]);
        assert_eq!(tokens, prediction[8..16].to_vec());
        // Usage is readable before observe consumes the pending round state.
        assert_eq!(policy.prediction_usage(1, 8, 8), Some((8, 0)));
        policy.observe(&[outcome(1, 9, 9, false)]);
        assert_eq!(policy.prediction_usage(1, 8, 8), None);
        assert_eq!(policy.take_prediction_counts(), vec![(1, 8, 0)]);

        // A wrong output has no match: hand back to DSpark and record fallback.
        let mut wrong = prompt.clone();
        wrong.extend_from_slice(&[3000, 3001, 3002, 3003, 3004]);
        policy.plan(&[(1, 40)], 64);
        assert!(!policy.plan_prediction(1, &wrong, 40, 39));
        let mut dspark = vec![77, 78];
        let neural = policy.shape(&mut [Proposal { id: 1, tokens: &mut dspark, head: None,
            history: &wrong, greedy: true }], 64);
        assert_eq!((neural, dspark.as_slice()), (vec![2], &[77, 78][..]));
        assert_eq!(policy.prediction_usage(1, 2, 1), None);
        policy.observe(&[outcome(1, 3, 2, false)]);
        assert!(policy.take_prediction_counts().is_empty());

        // A verified prediction round that is partially accepted reports rejects.
        policy.release(1);
        policy.install_prediction(2, &prediction);
        assert!(policy.plan_prediction(2, &history, 40, 39));
        let mut tokens = Vec::new();
        policy.shape(&mut [Proposal { id: 2, tokens: &mut tokens, head: None,
            history: &history, greedy: false }], 64);
        assert_eq!(tokens.len(), 8);
        policy.observe(&[outcome(2, 5, 3, false)]);
        assert_eq!(policy.take_prediction_counts(), vec![(2, 2, 2)]);
    }

    #[test]
    fn forced_runs_take_rows_first_and_are_not_taught_or_rejected() {
        let mut policy = Policy::new(length(None), 7, HeadScore::None);
        let left = vec![900, 901, 902];
        policy.install_prediction(1, &left);
        assert!(policy.plan_forced(1, &[500, 501, 502]));
        // A forced request owns its proposal: prediction does not plan for it,
        // and history does not reserve dSpark drafts for it.
        assert!(!policy.plan_prediction(1, &left, 40, 39));
        let depths = policy.plan(&[(1, 40), (2, 40)], 64);
        assert_eq!(depths[0], 0);
        assert!(depths[1] > 0);
        let (mut forced, mut drafted) = (vec![9, 9], vec![100, 101]);
        let neural = policy.shape(&mut [
            Proposal { id: 1, tokens: &mut forced, head: None, history: &left, greedy: true },
            Proposal { id: 2, tokens: &mut drafted, head: None, history: &left, greedy: true },
        ], 64);
        assert_eq!(neural[0], 0);
        assert_eq!(forced, vec![500, 501, 502],
            "forced rows are kept despite cold history and installed prediction");
        assert_eq!(drafted.len(), 2);
        // Prediction usage ignores forced requests, and observe does not teach
        // history or prediction state from forced outcomes.
        assert_eq!(policy.prediction_usage(1, 3, 3), None);
        assert!(policy.take_prediction_counts().is_empty());
        let before = policy.history.stats().rounds;
        policy.observe(&[outcome(1, 4, 4, false), outcome(2, 3, 3, false)]);
        assert_eq!(policy.history.stats().rounds, before + 1,
            "only the non-forced request's round teaches history");

        // Under row pressure forced rows are allocated first, never dropped by
        // the yield rule; only the physical budget caps them.
        assert!(policy.plan_forced(1, &[500, 501, 502]));
        policy.plan(&[(1, 40), (2, 40)], 64);
        let (mut forced, mut drafted) = (vec![], vec![77, 78]);
        policy.shape(&mut [
            Proposal { id: 1, tokens: &mut forced, head: None, history: &left, greedy: true },
            Proposal { id: 2, tokens: &mut drafted, head: None, history: &left, greedy: true },
        ], 3);
        assert_eq!(forced, vec![500]);
        assert!(drafted.is_empty(), "forced rows consume the single draft row first");
    }

    #[test]
    fn forced_rows_are_charged_their_real_rows_in_the_round_cost() {
        let mut policy = Policy::new(length(None), 7, HeadScore::None);
        for round in 0..64u64 {
            let rows = if round % 2 == 0 { 5 } else { 9 };
            let forced: Vec<u32> = (0..(rows - 1) as u32).map(|t| 500 + t).collect();
            assert!(policy.plan_forced(1, &forced));
            let mut tokens = Vec::new();
            policy.shape(&mut [Proposal { id: 1, tokens: &mut tokens, head: None,
                history: &[], greedy: true }], 64);
            assert_eq!(tokens.len(), rows - 1);
            let context = 4096 + round as usize;
            let round_us = 10_000 + 2_000 * rows as u64;
            policy.observe_timed(&[outcome(1, rows, rows, false)], Some(RoundTiming {
                lane: 0, round_us, draft_us: 0, verify_us: round_us, context: vec![context] }));
        }
        let (intercept, slope) = policy.history.cost_line(4096).expect("forced rounds warmed the cost line");
        assert!((intercept - 0.010).abs() < 1e-6, "intercept {intercept}");
        assert!((slope - 0.002).abs() < 1e-9, "slope {slope}");
    }

    #[test]
    fn draft_mode_and_snapshot_use_effective_pricing_activity() {
        use super::super::length::VerifyPricingChoice;
        let mut length = DraftLength::default();
        length.pricing.pricing = VerifyPricingChoice::On;
        let (_, unscored) = cuteafd_bench::context::capture_resolved(||
            Policy::new(length, 4, HeadScore::None));
        assert!(unscored.0.iter().any(|(key, value)| key == "draft-mode" && value == "adaptive"));
        assert!(!unscored.0.iter().any(|(key, value)| key == "draft-mode" && value == "priced"));
        let (scored_policy, scored) = cuteafd_bench::context::capture_resolved(||
            Policy::new(length, 4, HeadScore::Probability));
        assert!(scored.0.iter().any(|(key, value)| key == "draft-mode" && value == "priced"));
        assert!(!scored_policy.history.snapshot().get("verify_pricing").is_none());
    }

    /// Shape one mixed round through the union or legacy priced path: two
    /// scored requests (the first with an agreeing history copy), one forced
    /// request and one prediction request with fixed rows.
    fn priced_union_round(rows: usize, union: bool) -> (Vec<usize>, Vec<Vec<u32>>) {
        use super::super::length::{UnionPricingChoice, VerifyPricingChoice};
        let mut length = DraftLength::default();
        length.pricing.pricing = VerifyPricingChoice::On;
        length.pricing.row_ms = 2.0;
        length.pricing.row_share = 0.5;
        length.pricing.conf_gate = 0.1;
        length.pricing.union_pricing = if union { UnionPricingChoice::On } else { UnionPricingChoice::Off };
        length.pricing.row_fixed_ms = 0.5;
        let mut policy = Policy::new(length, 3, HeadScore::Probability);
        // Large learned non-row base: every positive-survival candidate pays
        // until the row budget or per-sequence cap binds.
        policy.history.observe_cost(0, 1, 1.0);
        let copy_history = repeating(8);
        let prediction: Vec<u32> = (2000..2060).collect();
        let mut prediction_history: Vec<u32> = (1000..1040).collect();
        prediction_history.extend_from_slice(&prediction[..8]);
        policy.install_prediction(4, &prediction);
        assert!(policy.plan_prediction(4, &prediction_history, 40, 39));
        assert!(policy.plan_forced(3, &[500, 501]));
        let depths = policy.plan(&[(1, 40), (2, 40), (3, 40), (4, 40)], rows);
        assert_eq!(depths, vec![3, 3, 0, 3]);
        let heads = [0.9f32, 0.8, 0.7];
        let mut first = vec![100, 101, 102];
        let mut second = vec![10, 11, 12];
        let mut forced = Vec::new();
        let mut predicted = Vec::new();
        let neural = policy.shape_with_padding(&mut [
            Proposal { id: 1, tokens: &mut first, head: Some(&heads), history: &copy_history, greedy: true },
            Proposal { id: 2, tokens: &mut second, head: Some(&heads), history: &[], greedy: true },
            Proposal { id: 3, tokens: &mut forced, head: None, history: &[], greedy: true },
            Proposal { id: 4, tokens: &mut predicted, head: None, history: &prediction_history, greedy: false },
        ], rows, Some(5), |_| None);
        (neural, vec![first, second, forced, predicted])
    }

    #[test]
    fn priced_union_history_shapes_calibrated_prefix_and_forced_budget() {
        let (neural, tokens) = priced_union_round(64, true);
        assert_eq!(neural, vec![3, 3, 0, 0]);
        assert_eq!(tokens[0], vec![100, 101, 102, 103], "neural prefix plus copy prefix");
        assert_eq!(tokens[1], vec![10, 11, 12]);
        assert_eq!(tokens[2], vec![500, 501], "forced rows stay first");
        assert_eq!(tokens[3], (2008..2012).collect::<Vec<u32>>(), "prediction rows stay first");
        let total = 4 + tokens.iter().map(Vec::len).sum::<usize>();
        assert!(total <= 64, "row budget {total}");
        // Union off takes the existing share-price path and matches this batch.
        let (legacy_neural, legacy_tokens) = priced_union_round(64, false);
        assert_eq!(legacy_neural, neural);
        assert_eq!(legacy_tokens, tokens);
        // Tight budget still reserves forced + prediction rows (2 + 4) first.
        let (tight_neural, tight_tokens) = priced_union_round(12, true);
        assert_eq!(tight_tokens[2], vec![500, 501]);
        assert_eq!(tight_tokens[3], (2008..2012).collect::<Vec<u32>>());
        let tight_total = 4 + tight_tokens.iter().map(Vec::len).sum::<usize>();
        assert_eq!(tight_total, 12, "tight row budget");
        assert_eq!(tight_neural[0] + tight_neural[1], 2);
    }

    #[test]
    fn union_shape_prices_preplanned_copy_rows_without_a_neural_draft() {
        use super::super::length::{UnionPricingChoice, VerifyPricingChoice};
        let mut length = DraftLength::default();
        length.pricing.pricing = VerifyPricingChoice::On;
        length.pricing.union_pricing = UnionPricingChoice::On;
        let mut policy = Policy::new(length, 3, HeadScore::Probability);
        policy.history.observe_cost(0, 1, 1.0);
        assert_eq!(policy.plan(&[(7, 40)], 64), [3]);
        policy.plan_copy(7, PreplannedCopy { tokens: vec![70, 71, 72], probability: 0.9 });
        let mut tokens = Vec::new();
        let neural = policy.shape_with_padding(&mut [Proposal {
            id: 7, tokens: &mut tokens, head: None, history: &[], greedy: true,
        }], 64, Some(5), |_| None);
        assert_eq!(neural, vec![0]);
        assert_eq!(tokens, vec![70, 71, 72]);
    }

    #[test]
    fn release_clears_a_pending_preplanned_copy_plan() {
        use super::super::length::{UnionPricingChoice, VerifyPricingChoice};
        let mut length = DraftLength::default();
        length.pricing.pricing = VerifyPricingChoice::On;
        length.pricing.union_pricing = UnionPricingChoice::On;
        let mut policy = Policy::new(length, 3, HeadScore::Probability);
        policy.history.observe_cost(0, 1, 1.0);
        policy.plan_copy(7, PreplannedCopy { tokens: vec![70, 71, 72], probability: 0.9 });
        policy.release(7);
        assert!(!policy.preplanned_copy.contains_key(&7));
        // A later request reusing the id must not consume the cancelled plan.
        assert_eq!(policy.plan(&[(7, 40)], 64), [3]);
        let mut tokens = Vec::new();
        let neural = policy.shape_with_padding(&mut [Proposal {
            id: 7, tokens: &mut tokens, head: None, history: &[], greedy: true,
        }], 64, Some(5), |_| None);
        assert_eq!(neural, vec![0]);
        assert!(tokens.is_empty(), "stale preplanned copy rows were consumed after release");
    }

    #[test]
    fn priced_history_shapes_the_calibrated_prefix_under_the_batch_price() {
        let mut length = DraftLength::default();
        length.pricing.pricing = super::super::length::VerifyPricingChoice::On;
        length.pricing.row_ms = 2.0;
        length.pricing.row_share = 0.5;
        length.pricing.conf_gate = 0.1;
        let mut policy = Policy::new(length, 5, HeadScore::Probability);
        assert!(policy.history.verify_pricing_active());
        // Base 30 ms at band 0; V(1)=2 ms. Same rates as the core pricing test:
        // k=4 drafts maximizes expected tokens per round ms.
        policy.history.observe_cost(0, 1, (30.0 + 2.0) / 1000.0);
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
        let scores = [0.9f32, 0.8, 0.7, 0.5, 0.4];
        let mut tokens: Vec<u32> = vec![10, 11, 12, 13, 14];
        let neural = policy.shape(&mut [Proposal { id: 1, tokens: &mut tokens,
            head: Some(&scores[..]), history: &[], greedy: false }], 64);
        assert_eq!((neural, tokens.len()), (vec![4], 4));
        assert_eq!(tokens, vec![10, 11, 12, 13]);
        // The priced policy has no unconditional explore row: a low-confidence
        // request verifies only its anchor.
        policy.plan(&[(2, 5)], 64);
        let low = [0.05f32; 5];
        let mut anchor_only: Vec<u32> = vec![20, 21, 22, 23, 24];
        let neural = policy.shape(&mut [Proposal { id: 2, tokens: &mut anchor_only,
            head: Some(&low[..]), history: &[], greedy: false }], 64);
        assert_eq!((neural, anchor_only.len()), (vec![0], 0));
    }
}
