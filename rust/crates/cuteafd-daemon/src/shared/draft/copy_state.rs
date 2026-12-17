//! State-gated internal suffix-copy proposal state for the shared draft policy.
//!
//! This is the CPU-only WP-B interface consumed by WP-C. It never touches the
//! target, sampler, grammar or Spark paths: a proposal is deterministic draft
//! tokens that the existing sample-and-match verifier accepts or rejects.
//! With `CopySuffixConfig::default()` (disabled) every append/propose/observe
//! is a no-op, so the existing copy-extension path is byte-identical.

use super::copy_suffix::{SuffixCopyIndex, DEFAULT_MAX_INDEXED_TOKENS, VIRTUAL_BASE};
use std::collections::HashMap;

pub(crate) const COPY_MAX_DEFAULT: usize = 12;
pub(crate) const COPY_MAX_LIMIT: usize = 64;

/// `DRAFT_COPY_SUFFIX` / `DRAFT_COPY_MAX` values carried from WP-A's
/// `DraftLength` (or the launcher environment). WP-C reads the keys and
/// constructs this struct; WP-B does not parse environment variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopySuffixConfig {
    pub enabled: bool,
    pub max_tokens: usize,
}

impl Default for CopySuffixConfig {
    fn default() -> Self {
        Self { enabled: false, max_tokens: COPY_MAX_DEFAULT }
    }
}

impl CopySuffixConfig {
    pub(crate) fn new(enabled: bool, max_tokens: usize) -> Self {
        Self { enabled, max_tokens }
    }

    pub(crate) fn normalized_max(self) -> usize {
        self.max_tokens.clamp(1, COPY_MAX_LIMIT)
    }
}

/// Output regions classified from generated text. Only non-prose tool/edit
/// states are proposable; reasoning, free prose, forced scaffold and unknown
/// state decline copy rather than risk the naive-copy regression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CopyState {
    ForcedScaffold,
    ToolName,
    Path,
    EditFind,
    EditRep,
    EditHeader,
    ToolArg,
    VisibleText,
    Reasoning,
    Unknown,
}

impl CopyState {
    pub(crate) const COUNT: usize = 10;

    fn index(self) -> usize {
        match self {
            Self::ForcedScaffold => 0,
            Self::ToolName => 1,
            Self::Path => 2,
            Self::EditFind => 3,
            Self::EditRep => 4,
            Self::EditHeader => 5,
            Self::ToolArg => 6,
            Self::VisibleText => 7,
            Self::Reasoning => 8,
            Self::Unknown => 9,
        }
    }

    fn from_index(index: usize) -> Self {
        match index {
            0 => Self::ForcedScaffold,
            1 => Self::ToolName,
            2 => Self::Path,
            3 => Self::EditFind,
            4 => Self::EditRep,
            5 => Self::EditHeader,
            6 => Self::ToolArg,
            7 => Self::VisibleText,
            8 => Self::Reasoning,
            _ => Self::Unknown,
        }
    }

    /// Minimum suffix match length for this output state, or `None` when the
    /// state must not propose copy. Path and edit-find blocks use min 4;
    /// other tool argument/header/edit-replacement states use min 8. Free
    /// prose (`VisibleText`), reasoning, forced scaffold and unknown decline.
    pub(crate) fn min_match(self) -> Option<usize> {
        match self {
            Self::Path | Self::EditFind => Some(4),
            Self::ToolName | Self::EditRep | Self::EditHeader | Self::ToolArg => Some(8),
            Self::ForcedScaffold | Self::VisibleText | Self::Reasoning | Self::Unknown => None,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ForcedScaffold => "forced_scaffold",
            Self::ToolName => "tool_name",
            Self::Path => "path",
            Self::EditFind => "edit_find",
            Self::EditRep => "edit_rep",
            Self::EditHeader => "edit_header",
            Self::ToolArg => "tool_arg",
            Self::VisibleText => "visible_text",
            Self::Reasoning => "reasoning",
            Self::Unknown => "unknown",
        }
    }

    fn is_scaffold_like(self) -> bool {
        matches!(self, Self::ForcedScaffold | Self::VisibleText | Self::Reasoning | Self::Unknown)
    }

    fn prior(self) -> f64 {
        match self {
            Self::Path => 0.85,
            Self::EditFind => 0.80,
            Self::EditRep | Self::ToolArg => 0.75,
            Self::ToolName | Self::EditHeader => 0.70,
            _ => 0.50,
        }
    }
}

/// Per-token metadata stored in the incremental suffix index. `line_break`
/// means the token text contains a newline; a line-capped proposal stops
/// before such a token. `region` identifies a contiguous output span/edit
/// block; region 0 is prompt context or scaffold and does not region-cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct CopyTokenMeta {
    pub state: CopyState,
    pub region: u32,
    pub line_break: bool,
}

impl Default for CopyState {
    fn default() -> Self {
        Self::Unknown
    }
}

/// Deterministic proposal returned to WP-C. `probability` is the conservative
/// per-token acceptance prior updated by right-censored outcomes; `cap` is the
/// configured maximum proposal length (before line/region/room truncation).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CopyProposal {
    pub tokens: Vec<u32>,
    pub match_len: usize,
    pub state: CopyState,
    pub probability: f64,
    pub cap: usize,
}

impl CopyProposal {
    /// Geometric expectation of accepted tokens under `probability`.
    pub(crate) fn expected_accepted(&self) -> f64 {
        let n = self.tokens.len();
        if n == 0 {
            return 0.0;
        }
        let p = self.probability.clamp(0.0, 1.0);
        if p >= 1.0 {
            return n as f64;
        }
        p * (1.0 - p.powi(n as i32)) / (1.0 - p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum ValueKind {
    #[default]
    ToolArg,
    Path,
    EditFind,
    EditRep,
    EditDsl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum EditMode {
    #[default]
    Other,
    Find,
    Rep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Outside,
    InsideInvoke,
    InValue(ValueKind),
}

const OPEN_MARKERS: [&str; 2] = ["<\u{FF5C}DSML\u{FF5C}", "<|DSML|"];
const CLOSE_MARKERS: [&str; 2] = ["</\u{FF5C}DSML\u{FF5C}", "</|DSML|"];

fn tag_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("{name}=\"");
    let start = tag.find(key.as_str())? + key.len();
    let rest = &tag[start..];
    rest.find('"').map(|end| &rest[..end])
}

fn mode_state(mode: EditMode) -> CopyState {
    match mode {
        EditMode::Other => CopyState::ToolArg,
        EditMode::Find => CopyState::EditFind,
        EditMode::Rep => CopyState::EditRep,
    }
}

/// Classify one character of an omp edit DSL `input` value at char index `idx`
/// in the current line. `@@:open` switches the path tail to `Path`; other
/// headers are `EditHeader`; body lines follow the last `@@:find*`/`@@:rep*`
/// block mode.
fn edit_char_state(line: &str, idx: usize, mode: EditMode) -> CopyState {
    if !line.starts_with("@@:") {
        return mode_state(mode);
    }
    let rest = &line[3..];
    let kw_len = rest.chars().take_while(|c| c.is_ascii_alphabetic() || *c == '_').count();
    let keyword: String = rest.chars().take(kw_len).collect();
    if idx < 3 + kw_len {
        return CopyState::EditHeader;
    }
    if keyword == "open" {
        let after = &rest[kw_len..];
        let lead = after.chars().take_while(|c| *c == ' ').count();
        let path_start = 3 + kw_len + lead;
        if idx >= path_start {
            return CopyState::Path;
        }
    }
    CopyState::EditHeader
}

fn edit_next_state(line: &str, mode: EditMode) -> CopyState {
    if line.is_empty() {
        return mode_state(mode);
    }
    let count = line.chars().count();
    let probe = format!("{line}x");
    edit_char_state(&probe, count, mode)
}

/// Streaming output-state detector for omp DSML tool-call wire text and edit
/// DSL blocks. It is intentionally conservative: unknown/free text is
/// `VisibleText` (declined), DSML tags are `ForcedScaffold` (declined), and
/// only parameter values/path/edit spans become proposable tool states.
#[derive(Clone, Debug)]
pub(crate) struct CopyStateMachine {
    mode: Mode,
    tool: Option<String>,
    probe: Option<String>,
    tag: Option<String>,
    tag_close: bool,
    region: u32,
    next_region: u32,
    span_state: CopyState,
    edit_mode: EditMode,
    edit_line: String,
}

impl Default for CopyStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyStateMachine {
    pub(crate) fn new() -> Self {
        Self {
            mode: Mode::Outside,
            tool: None,
            probe: None,
            tag: None,
            tag_close: false,
            region: 0,
            next_region: 0,
            span_state: CopyState::VisibleText,
            edit_mode: EditMode::Other,
            edit_line: String::new(),
        }
    }

    fn value_state(&self, kind: ValueKind) -> CopyState {
        match kind {
            ValueKind::Path => CopyState::Path,
            ValueKind::EditFind => CopyState::EditFind,
            ValueKind::EditRep => CopyState::EditRep,
            ValueKind::ToolArg => CopyState::ToolArg,
            ValueKind::EditDsl => edit_next_state(&self.edit_line, self.edit_mode),
        }
    }

    pub(crate) fn current_state(&self) -> CopyState {
        if self.tag.is_some() || self.probe.is_some() {
            return CopyState::ForcedScaffold;
        }
        match self.mode {
            Mode::Outside => CopyState::VisibleText,
            Mode::InsideInvoke => CopyState::ForcedScaffold,
            Mode::InValue(kind) => self.value_state(kind),
        }
    }

    pub(crate) fn current_region(&self) -> u32 {
        if self.tag.is_some() || self.probe.is_some() {
            0
        } else {
            self.region
        }
    }

    fn set_span(&mut self, state: CopyState) {
        if state != self.span_state {
            self.span_state = state;
            if state.is_scaffold_like() {
                self.region = 0;
            } else {
                self.next_region = self.next_region.saturating_add(1);
                self.region = self.next_region.max(1);
            }
        }
    }

    fn start_value(&mut self, kind: ValueKind) {
        self.mode = Mode::InValue(kind);
        self.edit_mode = EditMode::Other;
        self.edit_line.clear();
        self.span_state = self.value_state(kind);
        self.next_region = self.next_region.saturating_add(1);
        self.region = self.next_region.max(1);
    }

    fn finish_tag(&mut self, content: &str, close: bool) {
        if close {
            if content.contains("parameter") {
                self.mode = Mode::InsideInvoke;
                self.span_state = CopyState::ForcedScaffold;
                self.region = 0;
                self.edit_line.clear();
            } else if content.contains("invoke") {
                self.mode = Mode::Outside;
                self.tool = None;
                self.span_state = CopyState::ForcedScaffold;
                self.region = 0;
                self.edit_line.clear();
            }
            return;
        }
        if content.contains("invoke") {
            if let Some(name) = tag_attr(content, "name") {
                self.tool = Some(name.to_string());
                self.mode = Mode::InsideInvoke;
                self.span_state = CopyState::ForcedScaffold;
                self.region = 0;
            }
            return;
        }
        if content.contains("parameter") {
            let Some(name) = tag_attr(content, "name") else { return; };
            let tool = self.tool.as_deref().unwrap_or("");
            let kind = if matches!(name, "path" | "cwd" | "workdir") {
                ValueKind::Path
            } else if tool == "edit" && name == "old_string" {
                ValueKind::EditFind
            } else if tool == "edit" && name == "new_string" {
                ValueKind::EditRep
            } else if tool == "edit" && name == "input" {
                ValueKind::EditDsl
            } else {
                ValueKind::ToolArg
            };
            self.start_value(kind);
        }
    }

    fn finish_edit_line(&mut self) {
        let line = self.edit_line.as_str();
        if let Some(rest) = line.strip_prefix("@@:") {
            let kw: String = rest.chars().take_while(|c| c.is_ascii_alphabetic() || *c == '_').collect();
            if kw.starts_with("find") {
                self.edit_mode = EditMode::Find;
            } else if kw.starts_with("rep") || kw == "before" || kw == "after" {
                self.edit_mode = EditMode::Rep;
            } else {
                self.edit_mode = EditMode::Other;
            }
        }
    }

    fn step_edit_char(&mut self, c: char) -> CopyState {
        if c == '\n' {
            let idx = self.edit_line.chars().count().saturating_sub(1);
            let state = if self.edit_line.is_empty() {
                mode_state(self.edit_mode)
            } else {
                edit_char_state(&self.edit_line, idx, self.edit_mode)
            };
            self.finish_edit_line();
            self.edit_line.clear();
            return state;
        }
        if self.edit_line.len() < 256 {
            self.edit_line.push(c);
        }
        let idx = self.edit_line.chars().count().saturating_sub(1);
        edit_char_state(&self.edit_line, idx, self.edit_mode)
    }

    fn content_step(&mut self, c: char) -> CopyState {
        match self.mode {
            Mode::Outside => {
                self.span_state = CopyState::VisibleText;
                self.region = 0;
                CopyState::VisibleText
            }
            Mode::InsideInvoke => {
                self.span_state = CopyState::ForcedScaffold;
                self.region = 0;
                CopyState::ForcedScaffold
            }
            Mode::InValue(kind) => {
                let state = match kind {
                    ValueKind::EditDsl => self.step_edit_char(c),
                    _ => self.value_state(kind),
                };
                self.set_span(state);
                state
            }
        }
    }

    fn meta_state(&self) -> CopyState {
        if self.tag.is_some() {
            CopyState::ForcedScaffold
        } else {
            match self.mode {
                Mode::Outside => CopyState::VisibleText,
                Mode::InsideInvoke => CopyState::ForcedScaffold,
                Mode::InValue(kind) => self.value_state(kind),
            }
        }
    }

    fn step_char(&mut self, c: char) -> CopyState {
        if self.tag.is_some() {
            if c == '>' {
                let content = self.tag.take().unwrap_or_default();
                let close = self.tag_close;
                self.finish_tag(&content, close);
                return CopyState::ForcedScaffold;
            }
            if let Some(tag) = &mut self.tag {
                if tag.len() < 512 {
                    tag.push(c);
                }
            }
            return CopyState::ForcedScaffold;
        }
        if let Some(mut probe) = self.probe.take() {
            probe.push(c);
            let open_prefix = OPEN_MARKERS.iter().any(|m| m.starts_with(probe.as_str()));
            let close_prefix = CLOSE_MARKERS.iter().any(|m| m.starts_with(probe.as_str()));
            if open_prefix || close_prefix {
                if OPEN_MARKERS.iter().any(|m| *m == probe.as_str()) {
                    self.tag = Some(String::new());
                    self.tag_close = false;
                    return CopyState::ForcedScaffold;
                }
                if CLOSE_MARKERS.iter().any(|m| *m == probe.as_str()) {
                    self.tag = Some(String::new());
                    self.tag_close = true;
                    return CopyState::ForcedScaffold;
                }
                self.probe = Some(probe);
                return self.meta_state();
            }
            if probe.ends_with('<') {
                // A failed probe ending in `<` may be the start of a new DSML
                // marker (e.g. `<` followed by `<|DSML| ...`): flush the earlier
                // prefix as content and keep the trailing `<` as the new probe.
                probe.pop();
                let mut last = self.meta_state();
                for ch in probe.chars() {
                    last = self.content_step(ch);
                }
                self.probe = Some("<".to_string());
                return last;
            }
            let mut last = self.meta_state();
            for ch in probe.chars() {
                last = self.content_step(ch);
            }
            return last;
        }
        if c == '<' {
            self.probe = Some("<".to_string());
            return self.meta_state();
        }
        self.content_step(c)
    }

    /// Feed one token's decoded text and return the token's copy metadata.
    pub(crate) fn push_text(&mut self, text: &str) -> CopyTokenMeta {
        let line_break = text.contains('\n');
        let mut counts = [0usize; CopyState::COUNT];
        let mut regions = [0u32; CopyState::COUNT];
        for c in text.chars() {
            let state = self.step_char(c);
            let index = state.index();
            counts[index] += 1;
            regions[index] = if state.is_scaffold_like() { 0 } else { self.region };
        }
        let mut best = 0usize;
        for index in 0..CopyState::COUNT {
            if counts[index] >= counts[best] {
                best = index;
            }
        }
        let state = if counts[best] == 0 {
            self.current_state()
        } else {
            CopyState::from_index(best)
        };
        let region = if counts[best] == 0 {
            self.current_region()
        } else if state.is_scaffold_like() {
            0
        } else {
            regions[best]
        };
        CopyTokenMeta { state, region, line_break }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CopyTrack {
    accepted: u64,
    trials: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RegionFeedback {
    misses: u8,
    suppressed: bool,
    find_verified: bool,
    find_blocked: bool,
}

#[derive(Clone, Copy, Debug)]
struct PendingOutcome {
    state: CopyState,
    region: u32,
    reached_line_end: bool,
    find_first_line: bool,
}

/// Per-request suffix-copy state. WP-C owns one per live request (created with
/// the resolved `CopySuffixConfig`), seeds prompt tokens with
/// `append_context_token`, appends generated tokens with
/// `append_generated_token`, calls `propose(room)` before the draft pass, and
/// calls `observe(&proposal, accepted)` after verification.
#[derive(Debug)]
pub(crate) struct SuffixCopyState {
    config: CopySuffixConfig,
    index: SuffixCopyIndex<CopyTokenMeta>,
    machine: CopyStateMachine,
    tracks: [CopyTrack; CopyState::COUNT],
    regions: HashMap<u32, RegionFeedback>,
    pending: Option<PendingOutcome>,
}

impl SuffixCopyState {
    pub(crate) fn new(config: CopySuffixConfig) -> Self {
        Self {
            config,
            index: SuffixCopyIndex::new(DEFAULT_MAX_INDEXED_TOKENS),
            machine: CopyStateMachine::new(),
            tracks: [CopyTrack::default(); CopyState::COUNT],
            regions: HashMap::new(),
            pending: None,
        }
    }

    pub(crate) fn config(&self) -> CopySuffixConfig {
        self.config
    }

    pub(crate) fn current_state(&self) -> CopyState {
        self.machine.current_state()
    }

    pub(crate) fn current_region(&self) -> u32 {
        self.machine.current_region()
    }

    pub(crate) fn indexed_tokens(&self) -> usize {
        self.index.len()
    }

    fn probability(&self, state: CopyState) -> f64 {
        let track = self.tracks[state.index()];
        let prior = state.prior();
        let trials = track.trials as f64;
        let accepted = track.accepted as f64;
        ((prior * 8.0 + accepted) / (8.0 + trials)).clamp(0.02, 0.99)
    }

    /// Seed a prompt/context token. Context tokens are line-cap boundaries
    /// (newlines) but never become the current output state.
    pub(crate) fn append_context_token(&mut self, token: u32, text: &str) -> CopyTokenMeta {
        let meta = CopyTokenMeta {
            state: CopyState::VisibleText,
            region: 0,
            line_break: text.contains('\n'),
        };
        self.append_token_meta(token, meta);
        meta
    }

    /// Seed a prompt/context token when its newline metadata is already known.
    pub(crate) fn append_context_plain(&mut self, token: u32, line_break: bool) -> CopyTokenMeta {
        let meta = CopyTokenMeta { state: CopyState::VisibleText, region: 0, line_break };
        self.append_token_meta(token, meta);
        meta
    }

    /// Append one generated token decoded to `text`: updates the output state
    /// detector and the incremental suffix index. When disabled this is a
    /// no-op returning plain metadata.
    pub(crate) fn append_generated_token(&mut self, token: u32, text: &str) -> CopyTokenMeta {
        if !self.config.enabled {
            return CopyTokenMeta {
                state: CopyState::VisibleText,
                region: 0,
                line_break: text.contains('\n'),
            };
        }
        let meta = self.machine.push_text(text);
        self.index.append(token, meta);
        if meta.state == CopyState::EditFind && meta.line_break && meta.region != 0 {
            let feedback = self.regions.entry(meta.region).or_default();
            if !feedback.find_verified {
                feedback.find_blocked = true;
            }
        }
        meta
    }

    /// Append a token with externally supplied metadata (for tests or a
    /// runtime that already classified the token through the grammar state).
    pub(crate) fn append_token_meta(&mut self, token: u32, meta: CopyTokenMeta) {
        if !self.config.enabled {
            return;
        }
        self.index.append(token, meta);
        if meta.state == CopyState::EditFind && meta.line_break && meta.region != 0 {
            let feedback = self.regions.entry(meta.region).or_default();
            if !feedback.find_verified {
                feedback.find_blocked = true;
            }
        }
    }

    fn region_feedback(&mut self, region: u32) -> RegionFeedback {
        if self.regions.len() > 4096 {
            let keep = region.saturating_sub(2048);
            self.regions.retain(|key, _| *key >= keep);
        }
        *self.regions.entry(region).or_default()
    }

    /// Propose deterministic context-copy tokens for the current output state,
    /// capped by `DRAFT_COPY_MAX`, `available` verify rows, the candidate's
    /// line end and its region end. Returns `None` when disabled, in prose/
    /// scaffold/reasoning/unknown state, when no suffix meets the state's
    /// minimum match, or after state-gated 2-miss/first-line blocks.
    pub(crate) fn propose(&mut self, available: usize) -> Option<CopyProposal> {
        self.pending = None;
        if !self.config.enabled || available == 0 {
            return None;
        }
        let state = self.machine.current_state();
        let min_match = state.min_match()?;
        let region = self.machine.current_region();
        if region == 0 {
            self.pending = None;
            return None;
        }
        let feedback = self.region_feedback(region);
        if feedback.suppressed || (state == CopyState::EditFind && feedback.find_blocked) {
            self.pending = None;
            return None;
        }
        let (match_len, start) = self.index.suffix_match(min_match)?;
        let start_region = self.index.meta(start).map_or(0, |meta| meta.region);
        let cap = self.config.normalized_max();
        let limit = cap.min(available);
        let mut tokens = Vec::with_capacity(limit);
        let mut reached_line_end = false;
        for offset in 0..limit {
            let position = start + offset;
            let Some(token) = self.index.token(position) else { break; };
            if token >= VIRTUAL_BASE {
                break;
            }
            let Some(&meta) = self.index.meta(position) else { break; };
            if meta.line_break {
                reached_line_end = true;
                break;
            }
            if start_region != 0 && meta.region != start_region {
                reached_line_end = true;
                break;
            }
            tokens.push(token);
        }
        if tokens.is_empty() {
            self.pending = None;
            return None;
        }
        let find_first_line = state == CopyState::EditFind && !feedback.find_verified && !feedback.find_blocked;
        let probability = self.probability(state);
        let proposal = CopyProposal { tokens, match_len, state, probability, cap };
        self.pending = Some(PendingOutcome {
            state,
            region,
            reached_line_end,
            find_first_line,
        });
        Some(proposal)
    }

    /// Record the verified accepted count of the last proposal. Feedback is
    /// right-censored: a mismatch after `a` accepted tokens contributes `a + 1`
    /// trials (the accepted tokens plus the first failed token), a full
    /// success contributes its accepted tokens, and unverified tails after the
    /// first mismatch contribute nothing and are not failures.
    pub(crate) fn observe(&mut self, proposal: &CopyProposal, accepted: usize) {
        if !self.config.enabled {
            self.pending = None;
            return;
        }
        let offered = proposal.tokens.len();
        if offered == 0 {
            self.pending = None;
            return;
        }
        let accepted = accepted.min(offered);
        let track = &mut self.tracks[proposal.state.index()];
        track.accepted = track.accepted.saturating_add(accepted as u64);
        let trials = if accepted < offered { accepted + 1 } else { accepted };
        track.trials = track.trials.saturating_add(trials as u64);
        let pending = self.pending.take();
        let region = pending.map_or(self.machine.current_region(), |p| p.region);
        let mut feedback = self.region_feedback(region);
        if accepted == 0 {
            feedback.misses = feedback.misses.saturating_add(1);
            if feedback.misses >= 2 {
                feedback.suppressed = true;
            }
        } else {
            feedback.misses = 0;
        }
        if let Some(pending) = pending {
            if pending.find_first_line && pending.state == CopyState::EditFind
                && accepted > 0 && accepted == offered && pending.reached_line_end
            {
                feedback.find_verified = true;
            }
        }
        self.regions.insert(region, feedback);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dsml_open(tool: &str) -> String {
        format!("<\u{FF5C}DSML\u{FF5C} invoke name=\"{tool}\">\n")
    }

    fn dsml_param(name: &str, string: bool) -> String {
        format!("<\u{FF5C}DSML\u{FF5C} parameter name=\"{name}\" string=\"{string}\">")
    }

    fn dsml_close_param() -> String {
        format!("</\u{FF5C}DSML\u{FF5C} parameter>\n")
    }

    fn dsml_close_invoke() -> String {
        format!("</\u{FF5C}DSML\u{FF5C} invoke>\n")
    }

    #[test]
    fn state_machine_classifies_dsml_and_edit_dsl_but_declines_prose() {
        let mut machine = CopyStateMachine::new();
        let _ = machine.push_text("plain prose\n");
        assert_eq!(machine.current_state(), CopyState::VisibleText);
        assert!(machine.current_state().min_match().is_none());

        let mut text = dsml_open("edit");
        text.push_str(&dsml_param("path", true));
        let _ = machine.push_text(&text);
        assert_eq!(machine.current_state(), CopyState::Path);
        assert!(machine.current_region() > 0);
        let _ = machine.push_text("src/main.rs");
        assert_eq!(machine.current_state(), CopyState::Path);

        let _ = machine.push_text(&dsml_close_param());
        let _ = machine.push_text(&dsml_param("input", true));
        let _ = machine.push_text("@@:find\nold line\n");
        assert_eq!(machine.current_state(), CopyState::EditFind);
        let _ = machine.push_text("@@:rep\nnew line\n");
        assert_eq!(machine.current_state(), CopyState::EditRep);
        let _ = machine.push_text("@@:end\n");
        assert_eq!(machine.current_state(), CopyState::ToolArg);
        let _ = machine.push_text(&dsml_close_param());
        let _ = machine.push_text(&dsml_close_invoke());
        assert_eq!(machine.current_state(), CopyState::VisibleText);
    }

    #[test]
    fn path_copy_proposes_and_free_prose_declines() {
        let mut state = SuffixCopyState::new(CopySuffixConfig::new(true, COPY_MAX_DEFAULT));
        for token in [1u32, 2, 3, 4, 77, 88] {
            state.append_context_token(token, "ctx");
        }
        // Enter an edit path parameter value, then generate a suffix matching
        // the context's first four tokens.
        let mut open = dsml_open("edit");
        open.push_str(&dsml_param("path", true));
        state.append_generated_token(900, &open);
        assert_eq!(state.current_state(), CopyState::Path);
        for token in [1u32, 2, 3, 4] {
            state.append_generated_token(token, "a");
        }
        let proposal = state.propose(COPY_MAX_DEFAULT).expect("path copy hit");
        assert_eq!(proposal.match_len, 4);
        assert_eq!(proposal.state, CopyState::Path);
        assert_eq!(proposal.cap, COPY_MAX_DEFAULT);
        assert_eq!(proposal.tokens, vec![77, 88]);
        assert!(proposal.probability > 0.0 && proposal.probability < 1.0);
        assert!(proposal.expected_accepted() > 1.0);

        let _ = state.append_generated_token(901, &dsml_close_param());
        let _ = state.append_generated_token(902, &dsml_close_invoke());
        let _ = state.append_generated_token(903, "free prose");
        assert_eq!(state.current_state(), CopyState::VisibleText);
        assert!(state.propose(COPY_MAX_DEFAULT).is_none());
    }

    #[test]
    fn cap_line_and_virtual_tokens_stop_copy() {
        let mut state = SuffixCopyState::new(CopySuffixConfig::new(true, 3));
        for token in [1u32, 2, 3, 4, 70, 71, 72, 73] {
            state.append_context_token(token, "ctx");
        }
        let mut open = dsml_open("edit");
        open.push_str(&dsml_param("path", true));
        state.append_generated_token(900, &open);
        for token in [1u32, 2, 3, 4] {
            state.append_generated_token(token, "a");
        }
        let proposal = state.propose(12).expect("capped hit");
        assert_eq!(proposal.tokens, vec![70, 71, 72]);
        assert_eq!(proposal.cap, 3);
        // A newline flag on the candidate continuation stops before it.
        let mut line = SuffixCopyState::new(CopySuffixConfig::new(true, 12));
        for (token, line_break) in [(1u32, false), (2, false), (3, false), (4, false), (70, true)] {
            line.append_context_plain(token, line_break);
        }
        let mut open = dsml_open("edit");
        open.push_str(&dsml_param("path", true));
        line.append_generated_token(900, &open);
        for token in [1u32, 2, 3, 4] {
            line.append_generated_token(token, "a");
        }
        assert!(line.propose(12).is_none(), "line break before the only continuation token");
    }

    #[test]
    fn right_censored_feedback_counts_mismatch_token_not_tail() {
        let mut state = SuffixCopyState::new(CopySuffixConfig::new(true, 12));
        let proposal = CopyProposal {
            tokens: vec![1; 8],
            match_len: 4,
            state: CopyState::Path,
            probability: 0.85,
            cap: 12,
        };
        state.observe(&proposal, 3);
        let track = state.tracks[CopyState::Path.index()];
        assert_eq!((track.accepted, track.trials), (3, 4));
        state.observe(&proposal, 8);
        let track = state.tracks[CopyState::Path.index()];
        assert_eq!((track.accepted, track.trials), (11, 12));
        state.observe(&proposal, 0);
        let track = state.tracks[CopyState::Path.index()];
        assert_eq!((track.accepted, track.trials), (11, 13));
    }

    #[test]
    fn failed_probe_keeps_trailing_angle_as_new_dsml_probe() {
        let mut machine = CopyStateMachine::new();
        let _ = machine.push_text("x<<");
        let mut open = dsml_open("edit");
        open.push_str(&dsml_param("path", true));
        let _ = machine.push_text(&open);
        assert_eq!(machine.current_state(), CopyState::Path);
    }

    #[test]
    fn off_path_is_identity_and_default_config_is_off() {
        let config = CopySuffixConfig::default();
        assert_eq!(config, CopySuffixConfig { enabled: false, max_tokens: 12 });
        let mut state = SuffixCopyState::new(config);
        state.append_context_token(1, "a");
        state.append_generated_token(2, "b");
        assert_eq!(state.indexed_tokens(), 0);
        assert!(state.propose(12).is_none());
    }
}
