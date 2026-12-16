//! External OpenAI `prediction` copy drafting (Predicted Outputs).
//!
//! The tokenized predicted output is seeded into a suffix index before the
//! request's context, separated by a sentinel that can never be drafted:
//! `[sentinel, prediction..., sentinel, context...]`. Matching suffix n-grams
//! (`n = 3`, minimum match 4) therefore resynchronises after insertions,
//! deletions or a wrong token as soon as the generated tail matches any span
//! of the prediction again, and never crosses into the prompt or drafts the
//! sentinel. Pricing is per request and per match-length band, using decayed
//! observed acceptance with Mia's high continuation prior, probe/backoff,
//! and the alternative (dSpark) acceptance yield observed on non-prediction
//! rounds.

use std::collections::HashMap;

/// Non-vocabulary token separating the prediction from the prompt context and
/// any two multi-part prediction segments. Also the virtual-id base in Mia's
/// lookup: tokens `>= VBASE` are never drafted.
pub const VBASE: u32 = 1 << 24;
pub const SENTINEL: u32 = VBASE + 1;
/// Suffix index n-gram width: `min(3, min_match)` from Mia's lookup planner.
pub const NGRAM: usize = 3;
/// Shortest suffix match that can draft.
pub const MIN_MATCH: usize = 4;
/// Longest backward match extension considered.
pub const EXTEND_TO: usize = 64;
/// Recent occurrences of the suffix n-gram examined (newest first).
pub const CANDIDATES: usize = 64;
/// `(shortest match, continuation prior)` bands from Mia's lookup planner.
pub const BANDS: [(usize, f64); 4] = [(0, 0.45), (8, 0.7), (16, 0.8), (32, 0.9)];
pub const PRIOR_WEIGHT: f64 = 2.0;
pub const DECAY: f64 = 0.85;
pub const PROBE_EVERY: u32 = 2;
/// First offer width and the width after a round accepts every offered draft.
pub const INITIAL_OFFER: usize = 8;
pub const GROWN_OFFER: usize = 15;
pub const COPY_SPAN_BASE: f64 = 0.75;
pub const COPY_SPAN_SLOPE: f64 = 0.25;
pub const ALT_WINDOW: usize = 8;
/// DSpark alternative yield before any trailing non-prediction round exists
/// (Mia's `altYield` prior for a DSpark target).
pub const ALT_PRIOR: f64 = 1.0;

pub fn band_of(length: usize) -> usize {
    let mut band = 0;
    for (index, &(least, _)) in BANDS.iter().enumerate() {
        if length >= least { band = index; }
    }
    band
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub len: usize,
    pub end: Option<usize>,
}

impl Match {
    fn none() -> Self { Self { len: 0, end: None } }
}

/// Where every n-gram of a growing history ends, plus non-overlapping ranked
/// continuation proposals (Mia's `SuffixIndex`).
#[derive(Clone, Debug, Default)]
pub struct SuffixIndex {
    tokens: Vec<u32>,
    ends: HashMap<[u32; NGRAM], Vec<u32>>,
    indexed: usize,
}

impl SuffixIndex {
    pub fn new() -> Self { Self::default() }

    pub fn extend(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    pub fn tokens(&self) -> &[u32] { &self.tokens }

    fn key(&self, end: usize) -> [u32; NGRAM] {
        let mut key = [0u32; NGRAM];
        key.copy_from_slice(&self.tokens[end - NGRAM..end]);
        key
    }

    /// Index the n-grams ending at `indexed .. len - 1`; the n-gram ending at
    /// the history's end joins once a token follows it.
    fn index(&mut self) {
        let last = self.tokens.len();
        let mut end = self.indexed.max(NGRAM);
        while end < last {
            let key = self.key(end);
            self.ends.entry(key).or_default().push(end as u32);
            end += 1;
        }
        self.indexed = self.indexed.max(last);
    }

    /// In the highest matched band (`>= min_match`), prefer continuation up to
    /// `want`, then length, then recency; stops counting continuation tokens at
    /// any sentinel/virtual id (`>= VBASE`).
    pub fn match_ranked(&mut self, want: usize, min_match: usize) -> Match {
        let length_tokens = self.tokens.len();
        if length_tokens <= NGRAM { return Match::none(); }
        self.index();
        let key = self.key(length_tokens);
        let Some(ends) = self.ends.get(&key) else { return Match::none(); };
        let reach = EXTEND_TO.max(NGRAM);
        let mut best = Match::none();
        let mut best_band = 0usize;
        let mut best_avail = 0usize;
        let from = ends.len().saturating_sub(CANDIDATES);
        for &end_u32 in ends[from..].iter().rev() {
            let end = end_u32 as usize;
            let mut length = NGRAM;
            let limit = reach.min(end);
            while length < limit
                && self.tokens[end - 1 - length] == self.tokens[length_tokens - 1 - length]
            {
                length += 1;
            }
            if length < min_match {
                if best.end.is_none() && length > best.len {
                    best = Match { len: length, end: Some(end) };
                } else if best.len < min_match && length > best.len {
                    best = Match { len: length, end: Some(end) };
                }
                continue;
            }
            let band = band_of(length);
            let cap = want.min(length_tokens.saturating_sub(length).saturating_sub(end));
            let mut avail = 0usize;
            while avail < cap && self.tokens[end + avail] < VBASE { avail += 1; }
            if avail == 0 { continue; }
            let take = best.end.is_none() || best.len < min_match || band > best_band
                || (band == best_band
                    && (avail > best_avail || (avail == best_avail && length > best.len)));
            if take {
                best = Match { len: length, end: Some(end) };
                best_band = band;
                best_avail = avail;
            }
        }
        best
    }

    /// Up to `count` non-overlapping drafts from `match_ranked`, stopping
    /// cleanly before the suffix tail or any sentinel/virtual id.
    pub fn propose_ranked(&mut self, count: usize, min_match: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        let m = self.match_ranked(count, min_match);
        let Some(end) = m.end else { return m.len; };
        if m.len < min_match || count == 0 { return m.len; }
        let tokens = &self.tokens;
        let tail = tokens.len().saturating_sub(m.len);
        let limit = count.min(tail.saturating_sub(end));
        for &token in &tokens[end..end + limit] {
            if token >= VBASE { break; }
            out.push(token);
        }
        m.len
    }
}

/// One selected prediction proposal.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionPlan {
    pub tokens: Vec<u32>,
    pub band: usize,
    pub probability: f64,
}

/// Per-request prediction source and adaptive pricing state.
#[derive(Clone, Debug)]
pub struct PredictionRequest {
    prediction: Vec<u32>,
    index: SuffixIndex,
    /// Number of context tokens already appended to `index`.
    synced: usize,
    acc: [f64; BANDS.len()],
    tri: [f64; BANDS.len()],
    skipped: [u32; BANDS.len()],
    alt: [f64; ALT_WINDOW],
    alt_len: usize,
    alt_head: usize,
    doubled: bool,
}

impl PredictionRequest {
    pub fn new(prediction: &[u32]) -> Self {
        let mut request = Self {
            prediction: prediction.to_vec(),
            index: SuffixIndex::new(),
            synced: 0,
            acc: [0.; BANDS.len()],
            tri: [0.; BANDS.len()],
            skipped: [0; BANDS.len()],
            alt: [0.; ALT_WINDOW],
            alt_len: 0,
            alt_head: 0,
            doubled: false,
        };
        request.seed_index(&[]);
        request
    }

    fn seed_index(&mut self, context: &[u32]) {
        self.index = SuffixIndex::new();
        self.index.extend(&[SENTINEL]);
        self.index.extend(&self.prediction);
        self.index.extend(&[SENTINEL]);
        self.index.extend(context);
        self.synced = context.len();
    }

    pub fn prediction(&self) -> &[u32] { &self.prediction }

    /// Append the new tail of the request's `prompt + generated` context to
    /// the suffix index. A shrinking context (not produced by serving) rebuilds
    /// the index from the prediction and the supplied prefix.
    pub fn sync(&mut self, context: &[u32]) {
        if context.len() < self.synced {
            self.seed_index(context);
        } else if context.len() > self.synced {
            self.index.extend(&context[self.synced..]);
            self.synced = context.len();
        }
    }

    fn p_of(&self, band: usize) -> f64 {
        (self.acc[band] + BANDS[band].1 * PRIOR_WEIGHT) / (self.tri[band] + PRIOR_WEIGHT)
    }

    fn alt_yield(&self) -> f64 {
        if self.alt_len == 0 { return ALT_PRIOR; }
        let mut sum = 0.;
        for i in 0..self.alt_len {
            sum += self.alt[(self.alt_head + i) % ALT_WINDOW];
        }
        sum / self.alt_len as f64
    }

    fn push_alt(&mut self, accepted_drafts: f64) {
        self.alt[(self.alt_head + self.alt_len) % ALT_WINDOW] = accepted_drafts;
        if self.alt_len < ALT_WINDOW {
            self.alt_len += 1;
        } else {
            self.alt_head = (self.alt_head + 1) % ALT_WINDOW;
        }
    }

    fn expected_accepted(&self, probability: f64, drafts: usize) -> f64 {
        let mut run = 1.0;
        let mut tokens = 1.0;
        for _ in 0..drafts {
            run *= probability;
            tokens += run;
        }
        tokens - 1.0
    }

    /// Plan this round's drafts from the synced context, bounded by `room`
    /// (drafts the request may still emit) and `max_drafts` (the real per-request
    /// row cap). Returns `None` on no match or when the observed yield does not
    /// pay against the request's DSpark alternative; a skipped band is retried
    /// after `PROBE_EVERY` skipped rounds.
    pub fn plan(&mut self, room: usize, max_drafts: usize) -> Option<PredictionPlan> {
        if self.prediction.is_empty() || room == 0 || max_drafts == 0 { return None; }
        let real_cap = room.min(max_drafts);
        let offer_limit = if self.doubled { GROWN_OFFER } else { INITIAL_OFFER };
        let cap = real_cap.min(offer_limit);
        if cap == 0 { return None; }
        let mut tokens = Vec::with_capacity(cap);
        let length = self.index.propose_ranked(cap, MIN_MATCH, &mut tokens);
        if tokens.is_empty() || length < MIN_MATCH {
            self.doubled = false;
            return None;
        }
        let band = band_of(length);
        let q = self.p_of(band);
        let probe = band >= 1 && self.skipped[band].saturating_add(1) >= PROBE_EVERY;
        let probability = if band >= 1 && (q >= BANDS[1].1 || probe) {
            (COPY_SPAN_BASE + COPY_SPAN_SLOPE * q.max(BANDS[band].1)).min(0.995)
        } else {
            q.min(0.995)
        };
        let expected = self.expected_accepted(probability, tokens.len());
        let yield_ok = expected > 0.0 && expected >= self.alt_yield();
        if !yield_ok {
            self.skipped[band] = self.skipped[band].saturating_add(1);
            self.doubled = false;
            return None;
        }
        self.skipped[band] = 0;
        Some(PredictionPlan { tokens, band, probability })
    }

    /// Observe one verified prediction round: `offered` drafts were verified
    /// and `accepted` of them matched the target. Updates the band's decayed
    /// acceptance and the adaptive 8 -> 15 offer doubling.
    pub fn observe_prediction(&mut self, band: usize, offered: usize, accepted: usize) {
        let band = band.min(BANDS.len() - 1);
        let offered = offered as f64;
        let kept = accepted.min(offered as usize) as f64;
        self.acc[band] = self.acc[band] * DECAY + kept;
        self.tri[band] = self.tri[band] * DECAY + kept + if kept < offered { 1.0 } else { 0.0 };
        self.doubled = offered > 0.0 && kept >= offered;
    }

    /// Observe a round where the request used DSpark or no prediction matched:
    /// reset the adaptive offer and record the alternative's accepted drafts.
    pub fn observe_fallback(&mut self, accepted_drafts: usize) {
        self.doubled = false;
        self.push_alt(accepted_drafts as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt() -> Vec<u32> { (1000..1040).collect() }
    fn prediction() -> Vec<u32> { (2000..2060).collect() }

    fn plan(request: &mut PredictionRequest, history: &[u32], room: usize, max: usize) -> Option<Vec<u32>> {
        request.sync(history);
        request.plan(room, max).map(|plan| plan.tokens)
    }

    #[test]
    fn exact_prediction_drafts_the_continuation_and_grows_8_to_15() {
        let pred = prediction();
        let mut request = PredictionRequest::new(&pred);
        let mut history = prompt();
        history.extend_from_slice(&pred[..8]);
        // Four matched suffix tokens are the minimum; eight reach band 1.
        let first = plan(&mut request, &history, 64, 39).expect("exact prediction matches");
        assert_eq!(first, pred[8..16].to_vec());
        // Partial acceptance keeps the initial 8 offer.
        request.observe_prediction(1, 8, 5);
        history.extend_from_slice(&first[..5]);
        let again = plan(&mut request, &history, 64, 39);
        // One rejection lowers the band's yield below the DSpark prior.
        assert!(again.is_none() || again.as_ref().unwrap().len() <= 8);
        // Full acceptance doubles the offer to 15.
        let mut request = PredictionRequest::new(&pred);
        let mut history = prompt();
        history.extend_from_slice(&pred[..8]);
        let first = plan(&mut request, &history, 64, 39).unwrap();
        assert_eq!(first.len(), 8);
        request.observe_prediction(1, 8, 8);
        history.extend_from_slice(&first);
        assert_eq!(plan(&mut request, &history, 64, 39).unwrap(), pred[16..31].to_vec());
        // The request's remaining room caps the offer before the real limit.
        history.extend_from_slice(&pred[16..20]);
        assert_eq!(plan(&mut request, &history, 4, 39).unwrap(), pred[20..24].to_vec());
        // A lower real per-request draft limit caps the grown offer too.
        history.extend_from_slice(&pred[20..31]);
        assert_eq!(plan(&mut request, &history, 64, 5).unwrap(), pred[31..36].to_vec());
    }

    #[test]
    fn resyncs_after_insertion_and_deletion() {
        let pred = prediction();
        let prompt = prompt();
        // Insertion: output diverges after two predicted tokens, then re-enters
        // the prediction span; once four suffix tokens match, the tail is copied.
        let mut inserted = prompt.clone();
        inserted.extend_from_slice(&[pred[0], pred[1], 9001]);
        inserted.extend_from_slice(&pred[4..12]);
        let mut request = PredictionRequest::new(&pred);
        // Only three matched tokens have arrived: below min_match 4.
        let three = &inserted[..prompt.len() + 3 + 3];
        request.sync(three);
        assert!(request.plan(64, 39).is_none());
        request.sync(&inserted);
        let got = request.plan(64, 39).expect("four matched tokens resync").tokens;
        assert_eq!(got, pred[12..20].to_vec());

        // Deletion: skip prediction tokens, keep a matching tail of >= 4.
        let mut deleted = prompt.clone();
        deleted.extend_from_slice(&pred[0..2]);
        deleted.extend_from_slice(&pred[5..14]);
        let mut request = PredictionRequest::new(&pred);
        let got = plan(&mut request, &deleted, 64, 39).expect("deleted span resyncs");
        assert_eq!(got, pred[14..22].to_vec());
    }

    #[test]
    fn wrong_and_empty_predictions_do_not_draft() {
        let prompt = prompt();
        let mut wrong = prompt.clone();
        wrong.extend_from_slice(&(7000..7040).collect::<Vec<u32>>());
        let mut request = PredictionRequest::new(&prediction());
        assert!(plan(&mut request, &wrong, 64, 39).is_none());
        let mut empty = PredictionRequest::new(&[]);
        assert!(plan(&mut empty, &wrong, 64, 39).is_none());
        let mut empty_on_exact = PredictionRequest::new(&[]);
        let mut exact = prompt.clone();
        exact.extend_from_slice(&prediction());
        assert!(plan(&mut empty_on_exact, &exact, 64, 39).is_none());
    }

    #[test]
    fn prediction_longer_than_output_is_truncated_at_the_sentinel() {
        let pred = prediction();
        let mut history = prompt();
        history.extend_from_slice(&pred[..8]);
        let mut request = PredictionRequest::new(&pred);
        // Only 12 prediction tokens remain, but the offer asks for up to 39.
        let got = plan(&mut request, &history, 63, 39).expect("match");
        assert_eq!(got.len(), 8);
        // Consume the whole prediction: the next token would be the sentinel, so
        // no draft is proposed and none leaks from the prompt/context.
        history.extend_from_slice(&pred[8..]);
        let mut full = PredictionRequest::new(&pred);
        assert!(plan(&mut full, &history, 63, 39).is_none());
    }

    #[test]
    fn sentinel_isolates_prediction_from_prompt_and_never_drafts_it() {
        // Prompt begins like the prediction tail; a match must stop at sentinel.
        let pred = vec![2000u32, 2001, 2002, 2003, 2004, 2005];
        let mut history = vec![2000u32, 2001, 2002, 2003]; // equals pred prefix, no prompt
        let mut request = PredictionRequest::new(&pred);
        // Band 0's cold prior is below the DSpark prior; a zero DSpark yield
        // admits the 4-token match this test exercises.
        for _ in 0..8 { request.observe_fallback(0); }
        let got = plan(&mut request, &history, 64, 39).expect("prediction prefix matches");
        assert_eq!(got, vec![2004, 2005]);
        history.extend_from_slice(&got);
        // The prediction's next token is the sentinel: no draft, and certainly
        // not a prompt token that follows the sentinel in the index.
        assert!(plan(&mut request, &history, 64, 39).is_none());
        // A different request whose prompt starts with the remaining tokens must
        // not copy them from the prompt when the prediction is exhausted.
        let prompt = vec![2006u32, 2007, 2008, 2009, 2010, 2011];
        let mut history = prompt.clone();
        history.extend_from_slice(&[pred[4], pred[5]]);
        let mut request = PredictionRequest::new(&pred);
        let got = plan(&mut request, &history, 64, 39);
        assert!(got.is_none() || got.as_ref().is_some_and(|tokens| tokens.iter().all(|&t| t < VBASE)));
        // No proposal ever contains VBASE or above.
        for history_tail in [&pred[..4], &prompt[..]] {
            let mut request = PredictionRequest::new(&pred);
            let mut history = history_tail.to_vec();
            if let Some(tokens) = plan(&mut request, &history, 64, 39) {
                assert!(tokens.iter().all(|&token| token < VBASE));
            }
            history.push(0);
            if let Some(tokens) = plan(&mut request, &history, 64, 39) {
                assert!(tokens.iter().all(|&token| token < VBASE));
            }
        }
    }

    #[test]
    fn skipped_predictions_back_off_then_probe() {
        let pred = prediction();
        let mut history = prompt();
        history.extend_from_slice(&pred[..8]);
        let mut request = PredictionRequest::new(&pred);
        assert!(plan(&mut request, &history, 64, 39).is_some());
        // One fully rejected prediction lowers the band yield.
        request.observe_prediction(1, 8, 0);
        assert!(plan(&mut request, &history, 64, 39).is_none(), "first skip backs off");
        // The next skipped round probes the band again.
        assert!(plan(&mut request, &history, 64, 39).is_some(), "probe after two skips");
    }

    #[test]
    fn ngram_is_3_and_minimum_match_is_4() {
        assert_eq!(NGRAM, 3);
        assert_eq!(MIN_MATCH, 4);
        let pred = vec![3000u32, 3001, 3002, 3003, 3004, 3005, 3006, 3007];
        let mut request = PredictionRequest::new(&pred);
        request.sync(&[4000, 4001, 4002]); // unrelated
        // 3 matching suffix tokens are not enough.
        let mut three = prompt();
        three.extend_from_slice(&pred[..3]);
        request.sync(&three);
        assert!(request.plan(64, 39).is_none());
        // Four do match (band 0; once its alternative yield allows it).
        let mut four = three.clone();
        four.push(pred[3]);
        let mut request = PredictionRequest::new(&pred);
        request.sync(&four);
        // Band 0's cold prior is below the DSpark prior; a zero DSpark yield
        // admits it and proves the 4-token match path.
        for _ in 0..8 { request.observe_fallback(0); }
        let got = request.plan(64, 39).expect("four tokens match");
        assert_eq!(got.tokens, pred[4..8].to_vec());
    }

    #[test]
    fn greedy_verification_with_prediction_is_bitwise_lossless() {
        // Existing speculative verifier harness: exact and wrong predictions
        // produce the same emitted stream as plain greedy decode.
        let target: Vec<u32> = (10..140).collect();
        let prompt: Vec<u32> = (500..520).collect();
        let limit = 100usize;
        for prediction in [target[8..70].to_vec(), (900..950).collect::<Vec<u32>>()] {
            let mut prediction_request = PredictionRequest::new(&prediction);
            let mut committed = vec![target[0]];
            while committed.len() < limit {
                let mut context = prompt.clone();
                context.extend_from_slice(&committed);
                prediction_request.sync(&context);
                let remaining = limit - committed.len();
                let drafts = prediction_request
                    .plan(remaining, 39)
                    .map(|plan| plan.tokens)
                    .unwrap_or_default();
                let anchor = *committed.last().unwrap();
                let mut inputs = vec![anchor];
                inputs.extend_from_slice(&drafts[..drafts.len().min(remaining)]);
                let pos = committed.len();
                let target_next: Vec<u32> = (0..inputs.len())
                    .map(|row| target.get(pos + row).copied().unwrap_or(999))
                    .collect();
                let verified = crate::verify_dspark_greedy(&inputs, &target_next, 1, remaining).unwrap();
                assert!(!verified.emitted.is_empty());
                committed.extend_from_slice(&verified.emitted);
            }
            assert_eq!(&committed[..limit], &target[..limit]);
        }
    }
}
