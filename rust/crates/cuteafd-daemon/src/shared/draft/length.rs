//! One draft configuration for every family and speculator.
use super::copy::{COPY_MAX_DEFAULT, COPY_MAX_LIMIT};
use cuteafd_core::DraftControl;

/// `DRAFT_POLICY`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum DraftPolicyChoice {
    /// Keep the leading drafts while their calibrated product stays above 0.3, plus one explore.
    #[default]
    History,
    /// `history` with each round's cut set from the online ratio of non-row time per
    /// request to per-row time (`cuteafd_core::clamped`).
    Clamped,
    /// Verify no drafts.
    Off,
}

/// `DRAFT_VERIFY_PRICING`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum VerifyPricingChoice {
    /// Keep the measured history cut and its explore row.
    #[default]
    Off,
    /// Pick each request's verified prefix from the calibrated head by expected
    /// accepted tokens against the batch-dependent verify-row price.
    On,
}

/// `DRAFT_UNION_PRICING`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum UnionPricingChoice {
    /// Existing power-law batch-share verify-row price.
    #[default]
    Off,
    /// Causal fixed + expert-union row price, pricing copy rows jointly.
    On,
}

/// `DRAFT_COPY_SUFFIX` (P1 config carrier; consumed by WP-C).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum CopySuffixChoice {
    #[default]
    Off,
    On,
}

#[derive(Debug, Clone, Copy, PartialEq, clap::Args)]
pub(crate) struct VerifyPricingArgs {
    /// Opt-in confidence-head verify-row pricing (`DRAFT_VERIFY_PRICING`).
    #[arg(long = "draft-verify-pricing", env = "DRAFT_VERIFY_PRICING", global = true,
        value_enum, default_value_t)]
    pub pricing: VerifyPricingChoice,
    /// Marginal verify-row round ms at the C1 reference batch of 4 rows
    /// (`DRAFT_ROW_MS`): the measured ~+2 ms per extra row at C1.
    #[arg(long = "draft-row-ms", env = "DRAFT_ROW_MS", global = true,
        default_value_t = 2.0, value_parser = parse_positive_f64)]
    pub row_ms: f64,
    /// Batch-sharing exponent in [0, 1] (`DRAFT_ROW_SHARE`): an added row's
    /// price scales (4 / max(batch_rows, 4))^share, so C4/C8 rows sharing
    /// expert waves cost less than a C1 row.
    #[arg(long = "draft-row-share", env = "DRAFT_ROW_SHARE", global = true,
        default_value_t = 0.5, value_parser = parse_unit_interval)]
    pub row_share: f64,
    /// Minimum calibrated per-position confidence probability for a row
    /// (`DRAFT_CONF_GATE`); the request's verified prefix stops at the first
    /// position below it.
    #[arg(long = "draft-conf-gate", env = "DRAFT_CONF_GATE", global = true,
        default_value_t = 0.1, value_parser = parse_unit_interval)]
    pub conf_gate: f64,
    /// Opt-in union-aware row pricing (`DRAFT_UNION_PRICING`), requiring
    /// `DRAFT_VERIFY_PRICING=on`.
    #[arg(long = "draft-union-pricing", env = "DRAFT_UNION_PRICING", global = true,
        value_enum, default_value_t)]
    pub union_pricing: UnionPricingChoice,
    /// Non-MoE per-verify-row cost in ms (`DRAFT_ROW_FIXED_MS`), used with
    /// union pricing; finite 0..10 and below `DRAFT_ROW_MS` when union is on.
    #[arg(long = "draft-row-fixed-ms", env = "DRAFT_ROW_FIXED_MS", global = true,
        default_value_t = 0.5, value_parser = parse_fixed_ms)]
    pub row_fixed_ms: f64,
}

impl Default for VerifyPricingArgs {
    fn default() -> Self {
        Self { pricing: VerifyPricingChoice::Off, row_ms: 2.0, row_share: 0.5, conf_gate: 0.1,
            union_pricing: UnionPricingChoice::Off, row_fixed_ms: 0.5 }
    }
}

#[derive(Debug, Clone, Copy, clap::Args)]
pub(crate) struct DraftLength {
    /// Verify this many drafts every round, capped by the drafter's native block and the
    /// step's row budget: a fixed width for measurement. Unset follows `--draft-policy`.
    #[arg(long, env = "DRAFT_LENGTH", global = true, value_parser = parse)]
    pub draft_length: Option<usize>,
    /// How many drafts each request verifies.
    #[arg(long, global = true, value_enum, default_value_t)]
    pub draft_policy: DraftPolicyChoice,
    /// Zero preserves native attention; positive values bound shared draft context.
    #[arg(long, global = true, default_value_t = 0)]
    pub draft_context_window: usize,
    /// Verify-row pricing (`DRAFT_VERIFY_PRICING`, default off): expected
    /// confidence-head acceptances against a batch-dependent row price.
    #[command(flatten)]
    pub pricing: VerifyPricingArgs,
    /// Enable the state-gated internal suffix-copy proposer (`DRAFT_COPY_SUFFIX`,
    /// default off; consumed by WP-C).
    #[arg(long = "draft-copy-suffix", env = "DRAFT_COPY_SUFFIX", global = true,
        value_enum, default_value_t)]
    pub copy_suffix: CopySuffixChoice,
    /// Maximum tokens per suffix-copy proposal (`DRAFT_COPY_MAX`, 1..=64,
    /// default 12; consumed by WP-C).
    #[arg(long = "draft-copy-max", env = "DRAFT_COPY_MAX", global = true,
        default_value_t = COPY_MAX_DEFAULT, value_parser = parse_copy_max)]
    pub copy_max: usize,
}

impl Default for DraftLength {
    fn default() -> Self {
        Self {
            draft_length: None,
            draft_policy: DraftPolicyChoice::default(),
            draft_context_window: 0,
            pricing: VerifyPricingArgs::default(),
            copy_suffix: CopySuffixChoice::Off,
            copy_max: COPY_MAX_DEFAULT,
        }
    }
}

fn parse(value: &str) -> Result<usize, String> {
    value.parse::<usize>().ok().filter(|&n| n > 0)
        .ok_or_else(|| "draft length must be a positive integer".into())
}

fn parse_positive_f64(value: &str) -> Result<f64, String> {
    let parsed: f64 = value.parse().map_err(|_| "must be a positive number".to_string())?;
    (parsed.is_finite() && parsed > 0.0).then_some(parsed)
        .ok_or_else(|| "must be a positive finite number".to_string())
}

fn parse_unit_interval(value: &str) -> Result<f64, String> {
    let parsed: f64 = value.parse().map_err(|_| "must be a number in [0, 1]".to_string())?;
    (parsed.is_finite() && (0.0..=1.0).contains(&parsed)).then_some(parsed)
        .ok_or_else(|| "must be a number in [0, 1]".to_string())
}

fn parse_fixed_ms(value: &str) -> Result<f64, String> {
    let parsed: f64 = value.parse().map_err(|_| "must be a number in [0, 10]".to_string())?;
    (parsed.is_finite() && (0.0..=10.0).contains(&parsed)).then_some(parsed)
        .ok_or_else(|| "must be a number in [0, 10]".to_string())
}

fn parse_copy_max(value: &str) -> Result<usize, String> {
    let parsed = value.parse::<usize>().ok()
        .filter(|n| (1..=COPY_MAX_LIMIT).contains(n))
        .ok_or_else(|| format!("must be an integer in 1..={COPY_MAX_LIMIT}"))?;
    Ok(parsed)
}

impl DraftLength {
    pub fn report_inactive(self, active: bool) {
        if !active {
            if let Some(length) = self.draft_length {
                tracing::info!("DRAFT_LENGTH={length} ignored: no speculator");
            }
            cuteafd_bench::context::set_resolved("draft-mode", "no speculation");
        }
    }

    /// A fixed width wins over the policy; it is a measurement override.
    pub fn control(self) -> DraftControl {
        match (self.draft_length, self.draft_policy) {
            (Some(length), _) => DraftControl::Fixed(length),
            (None, DraftPolicyChoice::History | DraftPolicyChoice::Clamped) => DraftControl::History,
            (None, DraftPolicyChoice::Off) => DraftControl::Off,
        }
    }

    /// `DRAFT_VERIFY_PRICING=on`: confidence-head verify-row pricing.
    pub fn verify_pricing_enabled(self) -> bool {
        self.pricing.pricing == VerifyPricingChoice::On
    }
    /// Whether pricing is effectively active for `head`: enabled, on the
    /// `history` control, and backed by a scored head (unscored MTP/V4 heads
    /// keep the ordinary history cut).
    pub fn verify_pricing_active(self, head: cuteafd_core::HeadScore) -> bool {
        self.verify_pricing_enabled()
            && self.control() == DraftControl::History
            && !matches!(head, cuteafd_core::HeadScore::None)
    }
    /// `DRAFT_UNION_PRICING=on`: fixed + expert-union verify-row pricing.
    pub fn verify_union_pricing_enabled(self) -> bool {
        self.pricing.union_pricing == UnionPricingChoice::On
    }
    pub fn draft_row_ms(self) -> f64 { self.pricing.row_ms }
    pub fn draft_row_share(self) -> f64 { self.pricing.row_share }
    pub fn draft_conf_gate(self) -> f64 { self.pricing.conf_gate }
    pub fn draft_row_fixed_ms(self) -> f64 { self.pricing.row_fixed_ms }
    pub fn draft_copy_suffix_enabled(self) -> bool { self.copy_suffix == CopySuffixChoice::On }
    pub fn draft_copy_max(self) -> usize { self.copy_max }

    /// The keep cut each `history` round uses.
    pub fn cut_rule(self) -> cuteafd_core::CutRule {
        match (self.draft_length, self.draft_policy) {
            (None, DraftPolicyChoice::Clamped) => cuteafd_core::CutRule::Clamped,
            _ => cuteafd_core::CutRule::Fixed,
        }
    }

    /// The most drafts a round verifies from a drafter whose native block is `native`.
    pub fn effective(self, native: usize) -> usize {
        match self.control() {
            DraftControl::History => native,
            DraftControl::Fixed(length) => length.min(native),
            DraftControl::Off => 0,
        }
    }

    /// The card's draft mode for a drafter whose score source is `head`.
    pub fn label(self, native: usize, head: cuteafd_core::HeadScore) -> String {
        let active = self.verify_pricing_active(head);
        self.label_with_active(native, active)
    }
    /// The card's draft mode using a resolved effective activity (the
    /// `DraftHistory::verify_pricing_active()` of the constructed policy).
    pub fn label_with_active(self, native: usize, pricing_active: bool) -> String {
        match self.control() {
            DraftControl::History if pricing_active => if self.verify_union_pricing_enabled() {
                "priced-union".into()
            } else {
                "priced".into()
            },
            DraftControl::History if self.cut_rule() == cuteafd_core::CutRule::Clamped => "clamped".into(),
            DraftControl::History => "adaptive".into(),
            DraftControl::Fixed(_) => format!("fixed {}", self.effective(native)),
            DraftControl::Off => "no speculation".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Commands};
    use crate::shared::draft::history::Policy;
    use clap::Parser;
    use cuteafd_core::HeadScore;

    fn config(command: &str, extra: &[&str]) -> DraftLength {
        let mut argv = vec!["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so"];
        if matches!(command, "serve-native" | "serve-step5") { argv.extend(["--peers", "127.0.0.1:19441"]); }
        argv.extend(extra);
        match Cli::try_parse_from(argv).unwrap().command {
            Commands::ServeNative(a) => a.draft_length,
            Commands::ServeDsv4(a) => a.draft_length,
            Commands::ServeGlm(a) => a.draft_length,
            Commands::ServeGlmf(a) => a.draft_length,
            Commands::ServeMimo(a) => a.draft_length,
            Commands::ServeKimi(a) => a.draft_length,
            Commands::ServeMuse(a) => a.draft_length,
            Commands::ServeMinimax(a) => a.draft_length,
            Commands::ServeInkling2(a) => a.draft_length,
            Commands::ServeInkling2Mini(a) => a.draft_length,
            Commands::ServeQwen4(a) => a.draft_length,
            Commands::ServeQwen35(a) => a.draft_length,
            Commands::ServeStep5(a) => a.draft_length,
            _ => panic!("not a family serve command"),
        }
    }

    fn contract(command: &str, native: usize) {
        let unset = config(command, &[]);
        assert_eq!((unset.control(), unset.effective(native), unset.label(native, HeadScore::None)),
            (DraftControl::History, native, "adaptive".to_string()));
        let off = config(command, &["--draft-policy", "off"]);
        assert_eq!((off.control(), off.effective(native), off.label(native, HeadScore::None)),
            (DraftControl::Off, 0, "no speculation".to_string()));
        // `clamped` is `history` with a per-round cut, on every family.
        let clamped = config(command, &["--draft-policy", "clamped"]);
        assert_eq!((clamped.control(), clamped.cut_rule(), clamped.effective(native), clamped.label(native, HeadScore::None)),
            (DraftControl::History, cuteafd_core::CutRule::Clamped, native, "clamped".to_string()));
        assert_eq!(unset.cut_rule(), cuteafd_core::CutRule::Fixed);
        // A fixed width still overrides it.
        assert_eq!(config(command, &["--draft-policy", "clamped", "--draft-length", "2"]).cut_rule(),
            cuteafd_core::CutRule::Fixed);
        for requested in [1, 4, native + 10] {
            let value = requested.to_string();
            // A fixed width overrides the policy either way.
            for extra in [&["--draft-length", &value][..], &["--draft-length", &value, "--draft-policy", "off"]] {
                let length = config(command, extra);
                let effective = requested.min(native);
                assert_eq!(length.effective(native), effective);
                let (mut policy, settings) = cuteafd_bench::context::capture_resolved(||
                    Policy::new(length, native, HeadScore::None));
                assert!(policy.fixed());
                assert!(settings.0.iter().any(|(k, v)| k == "draft-mode" && v == &format!("fixed {effective}")));
                let mut context = cuteafd_bench::context::ServerContext::default();
                settings.apply(&mut context);
                context.resolve("draft", "/drafter");
                assert_eq!(cuteafd_bench::server::configuration(&context, &Default::default()).draft,
                    format!("fixed {effective}"));
                assert_eq!(policy.plan(&[(1, 64)], 64), [effective]);
                let requests: Vec<_> = (0..16).map(|id| (id, 64)).collect();
                let capped = policy.plan(&requests, 24);
                assert!(capped.iter().all(|&n| n <= effective));
                assert_eq!(capped.iter().sum::<usize>() + requests.len(), 24.min(16 * (effective + 1)));
            }
        }
        assert!(parse("0").is_err());
        assert!(parse("-1").is_err());
        assert!(Cli::try_parse_from(["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so",
            "--draft-policy", "simple"]).is_err());
    }

    #[test]
    fn inactive_override_reports_no_speculation() {
        let (_, settings) = cuteafd_bench::context::capture_resolved(||
            DraftLength { draft_length: Some(4), ..Default::default() }.report_inactive(false));
        let mut context = cuteafd_bench::context::ServerContext::default();
        settings.apply(&mut context);
        assert_eq!(context.draft_mode(), "no speculation");
        assert_eq!(cuteafd_bench::server::configuration(&context, &Default::default()).draft, "no speculation");
    }

    #[test]
    fn verify_pricing_keys_default_off_and_translate() {
        let unset = config("serve-native", &[]);
        assert!(!unset.verify_pricing_enabled());
        assert!(!unset.verify_union_pricing_enabled());
        assert_eq!((unset.draft_row_ms(), unset.draft_row_share(), unset.draft_conf_gate()),
            (2.0, 0.5, 0.1));
        assert_eq!(unset.draft_row_fixed_ms(), 0.5);
        assert!(!unset.draft_copy_suffix_enabled());
        assert_eq!(unset.draft_copy_max(), 12);
        let tuned = config("serve-native", &["--draft-verify-pricing", "on",
            "--draft-row-ms", "1.5", "--draft-row-share", "0.25", "--draft-conf-gate", "0.2"]);
        assert!(tuned.verify_pricing_enabled());
        assert!(!tuned.verify_union_pricing_enabled());
        assert_eq!((tuned.draft_row_ms(), tuned.draft_row_share(), tuned.draft_conf_gate()),
            (1.5, 0.25, 0.2));
        assert_eq!(tuned.label(7, HeadScore::Probability), "priced");
        assert_eq!(tuned.label(7, HeadScore::None), "adaptive");
        assert_eq!(tuned.label_with_active(7, false), "adaptive");
        let union = config("serve-native", &["--draft-verify-pricing", "on",
            "--draft-union-pricing", "on", "--draft-row-fixed-ms", "0.75"]);
        assert!(union.verify_pricing_enabled() && union.verify_union_pricing_enabled());
        assert_eq!(union.draft_row_fixed_ms(), 0.75);
        assert_eq!(union.label(7, HeadScore::Probability), "priced-union");
        assert_eq!(union.label(7, HeadScore::None), "adaptive");
        assert_eq!(union.label_with_active(7, false), "adaptive");
        // Union pricing requires verify pricing; with it off the label is not priced.
        let union_only = config("serve-native", &["--draft-union-pricing", "on"]);
        assert!(union_only.verify_union_pricing_enabled());
        assert!(!union_only.verify_pricing_enabled());
        assert_eq!(union_only.label(7, HeadScore::Probability), "adaptive");
        let copy = config("serve-native", &["--draft-copy-suffix", "on", "--draft-copy-max", "3"]);
        assert!(copy.draft_copy_suffix_enabled());
        assert_eq!(copy.draft_copy_max(), 3);
        for extra in [
            &["--draft-row-ms", "0"][..],
            &["--draft-conf-gate", "1.2"][..],
            &["--draft-row-fixed-ms", "-0.1"][..],
            &["--draft-row-fixed-ms", "10.1"][..],
            &["--draft-row-fixed-ms", "nan"][..],
            &["--draft-copy-max", "0"][..],
            &["--draft-copy-max", "65"][..],
            &["--draft-copy-suffix", "yes"][..],
        ] {
            let mut argv = vec!["cuteafd", "serve-native", "--snapshot", "/model",
                "--native-lib", "/native.so", "--peers", "127.0.0.1:19441"];
            argv.extend_from_slice(extra);
            assert!(Cli::try_parse_from(argv).is_err(), "accepted {extra:?}");
        }
    }

    #[test] fn v41() { contract("serve-native", 7); }
    #[test] fn v4_markov_dspark() { contract("serve-dsv4", 5); }
    #[test] fn glm5_and_ml4() { contract("serve-glm", 7); contract("serve-glm", 5); }
    #[test] fn glm_flash() { contract("serve-glmf", 7); contract("serve-glmf", 8); }
    #[test] fn kimi() { contract("serve-kimi", 7); contract("serve-kimi", 16); }
    #[test] fn muse() { contract("serve-muse", 7); }
    #[test] fn minimax() { contract("serve-minimax", 7); }
    #[test] fn inkling() { contract("serve-inkling2", 8); }
    #[test] fn inkling_mini() { contract("serve-inkling2-mini", 8); }
    #[test] fn mimo() { contract("serve-mimo", 7); contract("serve-mimo", 3); }
    #[test] fn qwen35() { contract("serve-qwen35", 7); contract("serve-qwen35", 3); }
    #[test] fn qwen4() { contract("serve-qwen4", 3); }
    #[test] fn step5() { contract("serve-step5", 3); }
}
