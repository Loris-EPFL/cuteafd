//! Layout selection stays outside lane execution and uses static dispatch.
// A dropped transport result (a failed reset or re-bootstrap) is a bug here.
#![deny(unused_must_use)]
use super::*;
use crate::families::deepseek_v41::v41_experts::dspark::{DsparkChain, DistributedDsparkChain};
use crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass;
use crate::shared::serve::lane_phase::PhaseHandle;
use super::super::lane_stagger::{
    estimate_lane_rows, estimate_verify_rows, model_times_for_rows, plan_layout, LayoutPlan,
    ModelTimes, StaggerConfig,
};
use super::super::prefill_target::PrefillTarget;

/// One decode call's stagger plan. `gate` is present only when the
/// `V41_LANE_STAGGER` key is armed; the default-off path passes `None`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeLayout<'a> {
    pub(crate) plan: LayoutPlan,
    pub(crate) gate: Option<&'a PhaseHandle>,
}

impl DecodeLayout<'_> {
    fn two_lane(self) -> bool {
        matches!(self.plan, LayoutPlan::Lanes { .. })
    }
}

/// Disables the shared phase gate before a single-lane decode round and on
/// every path that leaves a planned decode call. Dropping the guard is always
/// safe, including on errors and worker panics.
pub(super) struct StaggerReset<'a>(&'a PhaseHandle);

impl<'a> StaggerReset<'a> {
    pub(super) fn new(gate: &'a PhaseHandle) -> Self {
        let reset = Self(gate);
        reset.set_enabled(false);
        reset
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.0.set_enabled(enabled);
    }
}

impl Drop for StaggerReset<'_> {
    fn drop(&mut self) {
        self.0.set_enabled(false);
    }
}

fn disable_gate(layout: Option<DecodeLayout<'_>>) {
    if let Some(layout) = layout {
        if let Some(gate) = layout.gate {
            gate.set_enabled(false);
        }
    }
}

fn collect_members<T>(
    active: &[T],
    lane_of: &impl Fn(&T) -> Option<usize>,
    runnable: &impl Fn(&T) -> bool,
) -> [Vec<usize>; 2] {
    std::array::from_fn(|lane| active.iter().enumerate().filter_map(|(slot, entry)| {
        (runnable(entry) && lane_of(entry) == Some(lane)).then_some(slot)
    }).collect())
}

/// Choose and apply one decode call's layout from the active decoding cohort.
///
/// Members are the runnable decoding requests per lane. `recent_lane_rows` is
/// each lane's most recent staged round row total (zero before the first
/// program round of the process); `estimate_verify_rows` falls back to a
/// realistic 4-row-per-request guess for a fresh lane. With
/// `config.enabled == false` the cohort is not migrated (existing layout
/// identity). With the key on: `Merged` moves the active cohort to lane 0 and
/// recomputes members; the two-lane plans keep the admission-balanced lanes;
/// `Single` is untouched; `force` always selects stagger when both lanes are
/// populated. Returns the plan, member slots, per-request rows estimate and
/// the model times logged with the choice.
#[allow(clippy::too_many_arguments)]
pub(super) fn choose_layout<T>(
    active: &mut [T],
    decode_rows: usize,
    capacity: usize,
    config: &StaggerConfig,
    previous: Option<LayoutPlan>,
    recent_lane_rows: [u32; 2],
    lane_of: impl Fn(&T) -> Option<usize>,
    set_lane: impl Fn(&mut T, usize),
    runnable: impl Fn(&T) -> bool,
) -> (LayoutPlan, [Vec<usize>; 2], f64, ModelTimes) {
    let mut members = collect_members(active, &lane_of, &runnable);
    let active_requests_per_lane = [members[0].len(), members[1].len()];
    let rows_per_lane = estimate_lane_rows(recent_lane_rows, active_requests_per_lane, decode_rows);
    let rows_est = estimate_verify_rows(recent_lane_rows, active_requests_per_lane, decode_rows);
    let times = model_times_for_rows(active_requests_per_lane, rows_per_lane, config);
    let plan = plan_layout(
        active_requests_per_lane, rows_per_lane, decode_rows, capacity, config, previous);
    if config.enabled && plan.is_merged() {
        for entry in active.iter_mut() {
            if lane_of(entry).is_some() { set_lane(entry, 0); }
        }
        members = collect_members(active, &lane_of, &runnable);
    }
    (plan, members, rows_est, times)
}

pub(in crate::families::deepseek_v41::v41_native_serve) trait ServingTarget<'w, 'a>: PrefillTarget<'a> {
    type Chain: DraftChain<'a>;
    fn begin_request(transport: &mut Self::Transport) -> Result<()>;
    fn reset_connections(transport: &mut Self::Transport) -> Result<()>;
    /// One decode round over the lanes' `members`. `second` and
    /// `second_transport` are the second lane's owners, absent when one decode
    /// lane resolved (every member is then on lane 0).
    #[allow(clippy::too_many_arguments)]
    fn decode_round(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
        first: &mut Self, second: Option<&mut Self>, requests: &mut Requests<'a>,
        first_transport: &mut Self::Transport, second_transport: Option<&mut Self::Transport>,
        active: &mut [Option<Active<'a>>], members: &[Vec<usize>; 2],
        draft: Option<&mut DraftRuntime<'w, 'a, Self::Chain>>,
        prefixes: &mut PrefixCache<'a>, receive: &mpsc::Receiver<NativeRequest>,
        layout: Option<DecodeLayout<'_>>, recent_rows: &mut [u32; 2],
        wake: admission::Wake<'_>) -> Result<()>;
}

/// The second lane's pass and transport together, or neither (one resolved
/// lane, whose members are then all on lane 0).
fn second_lane<'p, P, T>(second: Option<&'p mut P>, transport: Option<&'p mut T>, members: &[Vec<usize>; 2])
    -> Result<Option<(&'p mut P, &'p mut T)>> {
    match (second, transport) {
        (Some(second), Some(transport)) => Ok(Some((second, transport))),
        (None, None) => {
            ensure!(members[1].is_empty(), "lane 1 has members but one decode lane resolved");
            Ok(None)
        }
        _ => anyhow::bail!("V4.1 second decode lane is missing its pass or transport"),
    }
}

impl<'w, 'a: 'w> ServingTarget<'w, 'a> for TargetPass<'_, 'a> {
    type Chain = DsparkChain<'w, 'a>;
    fn begin_request(transport: &mut Self::Transport) -> Result<()> {
        transport.begin_request(); Ok(())
    }
    fn reset_connections(transport: &mut Self::Transport) -> Result<()> {
        transport.reset_connections()
    }
    fn decode_round(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
        first: &mut Self, second: Option<&mut Self>, requests: &mut Requests<'a>,
        first_transport: &mut Self::Transport, second_transport: Option<&mut Self::Transport>,
        active: &mut [Option<Active<'a>>], members: &[Vec<usize>; 2],
        draft: Option<&mut DraftRuntime<'w, 'a, Self::Chain>>,
        prefixes: &mut PrefixCache<'a>, receive: &mpsc::Receiver<NativeRequest>,
        layout: Option<DecodeLayout<'_>>, recent_rows: &mut [u32; 2],
        wake: admission::Wake<'_>) -> Result<()> {
        let two_lane = layout.map_or(true, |layout| layout.two_lane());
        let second = second_lane(second, second_transport, members)?;
        match second {
            Some((second, second_transport))
                if two_lane && members.iter().all(|lane| !lane.is_empty()) =>
                independent::run(runtime, first, Some(second), requests, first_transport,
                    Some(second_transport), active, draft, prefixes, receive, recent_rows, wake),
            // One busy lane (always, with one resolved lane): the single-RTX
            // C1 path without shared-bank/async delivery, never gated.
            Some((second, second_transport)) if members[0].is_empty() => {
                disable_gate(layout);
                single_lane_round(lib, runtime, 1, second, requests, second_transport,
                    active, &members[1], draft, prefixes.turn_bank_enabled(), recent_rows)
            }
            _ => {
                disable_gate(layout);
                single_lane_round(lib, runtime, 0, first, requests, first_transport,
                    active, &members[0], draft, prefixes.turn_bank_enabled(), recent_rows)
            }
        }
    }
}

impl<'w, 'a: 'w> ServingTarget<'w, 'a> for DistributedTargetPass<'_, 'a> {
    type Chain = DistributedDsparkChain<'w, 'a>;
    fn begin_request(transport: &mut Self::Transport) -> Result<()> {
        transport.begin_request(); Ok(())
    }
    fn reset_connections(transport: &mut Self::Transport) -> Result<()> {
        let device = transport.device;
        device.run(|| transport.reset_connections())
    }
    fn decode_round(_lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
        first: &mut Self, second: Option<&mut Self>, requests: &mut Requests<'a>,
        first_transport: &mut Self::Transport, second_transport: Option<&mut Self::Transport>,
        active: &mut [Option<Active<'a>>], members: &[Vec<usize>; 2],
        draft: Option<&mut DraftRuntime<'w, 'a, Self::Chain>>,
        prefixes: &mut PrefixCache<'a>, receive: &mpsc::Receiver<NativeRequest>,
        layout: Option<DecodeLayout<'_>>, recent_rows: &mut [u32; 2],
        wake: admission::Wake<'_>) -> Result<()> {
        // The distributed path is not wired to the single-RTX stagger gate;
        // keep any supplied gate disabled if a caller ever passes one.
        disable_gate(layout);
        // A single active lane still drives its distributed draft via polling:
        // with two lanes the empty peer returns at once without joining
        // per-token work; with one resolved lane, lane 0 runs alone
        // (`LaneSet::run_one`) on the same lane loop.
        if second.is_none() { ensure!(members[1].is_empty(), "lane 1 has members but one decode lane resolved"); }
        independent::run(runtime, first, second, requests, first_transport,
            second_transport, active, draft, prefixes, receive, recent_rows, wake)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A reset that cannot restart its Spark exchange (a failed re-bootstrap)
    /// fails the call: serve then fails the request instead of sending the
    /// next wave into a stopped exchange. Both layouts forward the transport's
    /// result, and the module denies dropped results.
    use crate::shared::serve::lane_phase::LanePhaseGate;

    #[derive(Clone, Copy, Debug)]
    struct Entry { lane: usize, runnable: bool }

    fn cohort(lanes: &[usize]) -> Vec<Option<Entry>> {
        lanes.iter().map(|&lane| Some(Entry { lane, runnable: true })).collect()
    }

    fn choose(
        active: &mut Vec<Option<Entry>>,
        config: &StaggerConfig,
        previous: Option<LayoutPlan>,
        decode_rows: usize,
        capacity: usize,
        recent_lane_rows: [u32; 2],
    ) -> (LayoutPlan, [Vec<usize>; 2], f64, ModelTimes) {
        choose_layout(
            active.as_mut_slice(), decode_rows, capacity, config, previous, recent_lane_rows,
            |entry| entry.as_ref().map(|entry| entry.lane),
            |entry, lane| { if let Some(entry) = entry.as_mut() { entry.lane = lane; } },
            |entry| entry.as_ref().is_some_and(|entry| entry.runnable),
        )
    }

    fn enabled(min_active: usize) -> StaggerConfig {
        StaggerConfig { enabled: true, min_active, ..StaggerConfig::default() }
    }

    #[test]
    fn single_active_stays_on_the_single_lane_path() {
        let mut active = cohort(&[0]);
        let (plan, members, ..) = choose(&mut active, &enabled(4), None, 64, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Single);
        assert_eq!(members[0], vec![0]);
        assert!(members[1].is_empty());
        assert_eq!(active[0].unwrap().lane, 0);
    }

    #[test]
    fn two_active_default_merges_and_min_active_two_staggers() {
        let mut active = cohort(&[0, 1]);
        let (plan, members, ..) = choose(&mut active, &enabled(4), None, 64, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Merged);
        assert!(active.iter().flatten().all(|entry| entry.lane == 0));
        assert_eq!(members[0], vec![0, 1]);
        assert!(members[1].is_empty());

        let mut active = cohort(&[0, 1]);
        let (plan, members, ..) = choose(&mut active, &enabled(2), None, 64, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: true });
        assert_eq!(members.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 1]);
    }

    #[test]
    fn four_and_eight_active_stagger_while_sixteen_falls_back_to_lockstep() {
        for active in [
            vec![0, 0, 1, 1],
            vec![0, 0, 0, 0, 1, 1, 1, 1],
        ] {
            let count = active.len();
            let mut active = cohort(&active);
            let (plan, _, ..) = choose(&mut active, &enabled(4), None, 64, count, [0, 0]);
            assert_eq!(plan, LayoutPlan::Lanes { stagger: true }, "active={count}");
        }
        let lanes: Vec<usize> = (0..16).map(|index| index / 8).collect();
        let mut active = cohort(&lanes);
        let (plan, _, ..) = choose(&mut active, &enabled(4), None, 64, 16, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: false });
    }

    #[test]
    fn merged_plan_respects_capacity_and_row_budget() {
        let mut active = cohort(&[0, 1]);
        let (plan, _, ..) = choose(&mut active, &enabled(4), None, 64, 1, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: false }, "capacity 1 refuses merge");
        let mut active = cohort(&[0, 1]);
        let (plan, _, ..) = choose(&mut active, &enabled(4), None, 7, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: false }, "total rows 8 exceed budget 7");
        let mut active = cohort(&[0, 1]);
        let (plan, _, ..) = choose(&mut active, &enabled(4), None, 8, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Merged);
    }

    #[test]
    fn real_recent_lane_rows_and_force_override_fresh_fallback() {
        let mut active = cohort(&[0, 0, 1, 1]);
        let (fallback, _, rows_est, times) = choose(&mut active, &enabled(4), None, 64, 4, [0, 0]);
        assert_eq!(fallback, LayoutPlan::Lanes { stagger: true });
        assert_eq!(rows_est, 4.0);
        assert_eq!(times.rows_per_lane, [8.0, 8.0]);
        // A recent round that actually staged 32 rows in each lane moves the
        // estimate above the 20-row model guard, so the model chooses lockstep.
        let mut active = cohort(&[0, 0, 1, 1]);
        let (observed, _, rows_est, times) = choose(&mut active, &enabled(4), None, 64, 4, [32, 32]);
        assert_eq!(rows_est, 16.0);
        assert_eq!(times.rows_per_lane, [32.0, 32.0]);
        assert_eq!(observed, LayoutPlan::Lanes { stagger: false });
        // The diagnostic force mode selects stagger regardless of rows.
        let forced = StaggerConfig { force: true, ..enabled(4) };
        let mut active = cohort(&[0, 0, 1, 1]);
        let (plan, _, _, _) = choose(&mut active, &forced, None, 64, 4, [32, 32]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: true });
    }

    #[test]
    fn two_lane_plans_keep_admission_lanes_and_disabled_config_does_not_migrate() {
        let mut active = cohort(&[0, 0, 0, 1]);
        let (plan, members, ..) = choose(&mut active, &enabled(4), None, 64, 4, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: true });
        assert_eq!(members.iter().map(Vec::len).collect::<Vec<_>>(), vec![3, 1]);
        assert_eq!(active.iter().flatten().filter(|entry| entry.lane == 0).count(), 3);
        assert_eq!(active.iter().flatten().filter(|entry| entry.lane == 1).count(), 1);

        let mut active = cohort(&[0, 1]);
        let (plan, members, ..) = choose(&mut active, &StaggerConfig::default(), None, 64, 2, [0, 0]);
        assert_eq!(plan, LayoutPlan::Lanes { stagger: false });
        assert_eq!(members.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 1]);
        assert_eq!(active[0].unwrap().lane, 0);
        assert_eq!(active[1].unwrap().lane, 1);
    }

    #[test]
    fn stagger_reset_and_single_lane_plan_disable_the_gate() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        {
            let reset = StaggerReset::new(&gate);
            assert!(!gate.is_enabled(), "new guard clears an armed gate");
            reset.set_enabled(true);
            assert!(gate.is_enabled());
            disable_gate(Some(DecodeLayout { plan: LayoutPlan::Merged, gate: Some(&gate) }));
            assert!(!gate.is_enabled(), "single-lane path disables the gate");
            reset.set_enabled(true);
        }
        assert!(!gate.is_enabled(), "guard drop disables the gate");
    }

    #[test]
    fn scheduler_selects_layout_after_retirement_and_before_decode_round() {
        let source = include_str!("../scheduler.rs");
        let serve = &source[source.find("pub(super) fn serve<'w, 'a, P: ServingTarget<'w, 'a>>").unwrap()..];
        let serve = &serve[..serve.find("\n/// Process-wide device-terminal instrumentation.").unwrap()];
        let choose = serve.find("layout::choose_layout(").unwrap();
        assert_eq!(serve.matches("layout::choose_layout(").count(), 1);
        assert!(serve[..choose].contains("retire_done("));
        assert!(serve[..choose].contains("admission_loads("));
        assert!(choose < serve.find("P::decode_round(").unwrap());
        assert!(serve.contains("if let Some((config, gate)) = stagger.as_ref()"));
        assert!(serve.contains("t_lock_us = ?times.lock_us")
            && serve.contains("t_stagger_us = ?times.stagger_us")
            && serve.contains("t_merge_us = ?times.merge_us"));
        let layout = include_str!("layout.rs").split("#[cfg(test)]").next().unwrap();
        assert!(layout.matches("disable_gate(layout);").count() >= 3,
            "single-lane and distributed paths must disable the gate");
    }

    #[test]
    fn serving_resets_forward_the_transports_result() {
        let source = include_str!("layout.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("#![deny(unused_must_use)]"));
        let bodies: Vec<_> = source.split("fn reset_connections(transport: &mut Self::Transport) -> Result<()> {")
            .skip(1).map(|rest| rest.split("\n    }").next().unwrap()).collect();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].trim() == "transport.reset_connections()", "{}", bodies[0]);
        assert!(bodies[1].contains("device.run(|| transport.reset_connections())"), "{}", bodies[1]);
        assert!(bodies.iter().all(|body| !body.contains("Ok(())")), "{bodies:?}");
    }
}
