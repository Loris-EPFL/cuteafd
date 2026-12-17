//! Cross-lane merged Spark wave and the per-layer lane-skew diagnostic.
//!
//! Two decode lanes on one RTX dispatch the same layer `L` to the Sparks in
//! lockstep. Each Spark then serves two waves of the same layer whose routes
//! overlap heavily: a measured pair of 120-route waves selects 81.5 distinct
//! experts each and 123.8 together, so two separate requests read 163 experts'
//! weights where one merged request reads 123.8 (-24%). The runtime effect is
//! measured too: a merged 40-row unit computes in 2.57 ms against 2.95 ms for
//! the overlapped pair.
//!
//! `CUTEAFD_DIAG_V41_LANE_MERGE=on` (needs `DECODE_LANES=2` and one
//! coordinator RTX) turns that into one protocol-v2 request on the leading
//! lane's link: rows `[own rows, peer rows]`, one layer, both rows' own request
//! ids. The leader lands the reply and reduces its own rows with its own shared
//! contribution, then the peer's rows with the peer's contribution (offset
//! reduction; `shared/spark_waves.rs::Waves::reduce_from`), so the payload of
//! every row is the same sum of the same expert partials in the same rank
//! order as the per-lane path. Routes come from each lane's own router, so
//! greedy output is byte-identical; only wave composition changes.
//!
//! This is a yield-point interleave, not a serialising turn: the two lanes
//! meet at `[router, dispatch]` for one layer, the leader sends, and both lanes
//! run their shared expert and next-layer proof work while the wave is in
//! flight. A lane that finds no peer at the layer, an over-capacity union, a
//! device-ordered chain, or any error falls back to its own wave for that
//! layer; a missed round gate or a departing lane disables the merge for the
//! rest of the decode call (per-lane waves are still correct).
//!
//! `CUTEAFD_DIAG_V41_LANE_SKEW=on` measures, without merging anything, how far
//! apart the two lanes reach the same layer's dispatch (histogram of the
//! same-layer interval and of the layer distance at each sample) and writes it
//! under `CUTEAFD_PROFILE_DIR`.

use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_backbone_router::{mask_padded_routes, next_request_id, request_hidden_format, ExpertRow, RouterOutput};
use crate::shared::experts::staging::RouteStaging;
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// `CUTEAFD_DIAG_V41_LANE_MERGE`: `off` (default) or `on`. A `CUTEAFD_DIAG_*`
/// name because the launcher forwards exactly those to the coordinator
/// unchanged (`scripts/launch/run-family.sh`).
pub(crate) const LANE_MERGE_ENV: &str = "CUTEAFD_DIAG_V41_LANE_MERGE";
/// `CUTEAFD_DIAG_V41_LANE_SKEW`: `off` (default) or `on` (measurement only).
pub(crate) const LANE_SKEW_ENV: &str = "CUTEAFD_DIAG_V41_LANE_SKEW";

/// How long a lane waits for its peer at one layer before sending its own
/// wave. A layer's Spark wave is ~2-3 ms and the lanes' RTX work differs by
/// well under a millisecond, so 50 ms only expires on a broken peer.
const JOIN_TIMEOUT: Duration = Duration::from_millis(50);
/// How long a lane waits for its peer at a round gate (the peer may be in a
/// long layer, e.g. a 64-row verify). Expiry falls back to ungated rounds.
const GATE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long the leader waits for the follower's shared contribution (already
/// computed when it arrives; a broken peer is reported by its guard).
const COMPLETE_TIMEOUT: Duration = Duration::from_secs(30);
/// Same-layer samples further apart than this are not a "reached together"
/// pair (the lanes can be a whole round apart before the gate).
const SKEW_PAIR_WINDOW: Duration = Duration::from_millis(10);

fn flag(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Err(_) => Ok(false),
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "0" | "false" | "no" => Ok(false),
            "on" | "1" | "true" | "yes" => Ok(true),
            other => anyhow::bail!("{name} must be on or off, got {other:?}"),
        },
    }
}

/// Whether `CUTEAFD_DIAG_V41_LANE_MERGE=on` was requested (the serve's
/// eligibility checks apply to the merged wave only, not to the skew probe).
pub(crate) fn merge_requested() -> Result<bool> { flag(LANE_MERGE_ENV) }

/// A lane's half of the shared merge state plus its own round key.
#[derive(Clone)]
pub(crate) struct LaneMerge<'a> {
    state: Rc<JoinState>,
    devices: Rc<Devices<'a>>,
    stats: Rc<RefCell<Skew>>,
    lane: u8,
    round: Cell<Option<u64>>,
}

/// Create both decode lanes' handles, or `None` when both keys are off.
///
/// `max_rows` is one decode link's admitted capacity (the union of both lanes'
/// waves must not exceed it: the leader's request is carried by its own link).
pub(crate) fn lane_merge_pairs<'a>(lanes: u8, library: &'a NativeLibrary, max_rows: u32,
    device: i32) -> Result<Option<[LaneMerge<'a>; 2]>> {
    let merge = flag(LANE_MERGE_ENV)?;
    let skew = flag(LANE_SKEW_ENV)?;
    if !merge && !skew { return Ok(None); }
    if merge {
        ensure!(lanes == 2, "{LANE_MERGE_ENV}=on requires two decode lanes (DECODE_LANES=2)");
        ensure!(max_rows > 1, "{LANE_MERGE_ENV}=on requires a decode capacity of at least two rows");
        ensure!(device == 0, "{LANE_MERGE_ENV}=on supports one coordinator RTX");
        // The split reduction reads the slot's compact BF16 planes; a packed
        // or partial decode reply carries a per-slot codec the offset reduce
        // does not bind.
        ensure!(cuteafd_core::spark_reply::requested().decode() == cuteafd_core::SparkReplyFormat::Bf16,
            "{LANE_MERGE_ENV}=on requires the BF16 decode reply format");
    }
    let state = Rc::new(JoinState::new(merge, max_rows));
    let devices = Rc::new(Devices { library, max_rows, device,
        union: RefCell::new(None), outputs: RefCell::new(None), events: RefCell::new(None) });
    let stats = Rc::new(RefCell::new(Skew::new(skew)?));
    if merge {
        tracing::info!(max_rows, "V4.1 decode lanes merge same-layer Spark waves");
    }
    if skew {
        tracing::info!("V4.1 lane-skew diagnostic enabled");
    }
    Ok(Some([0u8, 1].map(|lane| LaneMerge { state: state.clone(), devices: devices.clone(),
        stats: stats.clone(), lane, round: Cell::new(None) })))
}

/// One lane's arrival at a layer's dispatch point.
struct Arrival {
    round: u64,
    layer: usize,
    rows: u32,
    layout: RouteStaging,
    sources: [CuteafdDeviceBuffer; 3],
    descriptor: Rc<Vec<ExpertRow>>,
    nvfp4: bool,
    placement: u64,
    /// The follower's router-stream event (re-recorded every layer): the
    /// leader's staging copies wait on it before reading the peer's buffers.
    router_event: *mut std::ffi::c_void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeaderKey {
    seq: u64,
    lane: u8,
    round: u64,
    layer: usize,
}

/// The pure host-side state: round gate, per-layer arrival slots and the
/// request/reply hand-over. No device owner lives here, so it is unit-testable.
struct JoinState {
    merge: bool,
    max_rows: u32,
    /// A lane of this decode call returned or failed: no gate, no merge.
    disabled: Cell<bool>,
    /// Which lane loops are still running this call.
    present: [Cell<bool>; 2],
    /// Round barrier: the lane's entered key, and the next key to hand out.
    round_in: [Cell<Option<u64>>; 2],
    next_round: Cell<u64>,
    arrival: [RefCell<Option<Rc<Arrival>>>; 2],
    leader: Cell<Option<LeaderKey>>,
    /// A (round, layer) the lanes agreed to send separately (union too wide);
    /// the countdown clears it once both lanes saw it.
    skip: Cell<Option<((u64, usize), u8)>>,
    next_seq: Cell<u64>,
    /// The follower's shared contribution for a merge sequence.
    shared: [RefCell<Option<(u64, Result<CuteafdDeviceBuffer, String>)>>; 2],
    /// The leader's completion for a merge sequence.
    finished: [RefCell<Option<(u64, Result<(), String>)>>; 2],
    /// Engagement counters: waves actually merged, and layers that sent their
    /// own wave instead, by reason (capacity, timeout, peer gone, config).
    merges: Cell<u64>,
    fallbacks: Cell<u64>,
    fallback_capacity: Cell<u64>,
    fallback_peer: Cell<u64>,
    fallback_config: Cell<u64>,
}

enum Try {
    Wait,
    Solo,
    Leader(Rc<Arrival>, u64),
    Follower(u64),
}

const fn peer_lane(lane: u8) -> usize { 1 - lane as usize }

impl JoinState {
    fn new(merge: bool, max_rows: u32) -> Self {
        Self {
            merge,
            max_rows,
            disabled: Cell::new(false),
            present: [Cell::new(true), Cell::new(true)],
            round_in: [Cell::new(None), Cell::new(None)],
            next_round: Cell::new(0),
            arrival: [RefCell::new(None), RefCell::new(None)],
            leader: Cell::new(None),
            skip: Cell::new(None),
            next_seq: Cell::new(0),
            shared: [RefCell::new(None), RefCell::new(None)],
            finished: [RefCell::new(None), RefCell::new(None)],
            merges: Cell::new(0),
            fallbacks: Cell::new(0),
            fallback_capacity: Cell::new(0),
            fallback_peer: Cell::new(0),
            fallback_config: Cell::new(0),
        }
    }

    fn bump(counter: &Cell<u64>) { counter.set(counter.get().wrapping_add(1)); }

    /// A new decode call: both lane loops are (re)present and every hand-over
    /// slot from the previous call is dropped.
    fn call_start(&self, two_lanes: bool) {
        self.disabled.set(!two_lanes || !self.merge);
        self.present[0].set(true);
        self.present[1].set(two_lanes);
        self.round_in[0].set(None);
        self.round_in[1].set(None);
        self.arrival[0].replace(None);
        self.arrival[1].replace(None);
        self.leader.set(None);
        self.skip.set(None);
        self.shared[0].replace(None);
        self.shared[1].replace(None);
        self.finished[0].replace(None);
        self.finished[1].replace(None);
    }

    fn disable(&self) { self.disabled.set(true); }

    fn running(&self, lane: usize) -> bool {
        self.merge && !self.disabled.get() && self.present[lane].get() && self.present[peer_lane_s(lane)].get()
    }

    /// Enter `lane`'s next round barrier. `None` when ungated; otherwise the
    /// round key this lane shares with its peer.
    fn round_enter(&self, lane: usize) -> Option<u64> {
        if !self.running(lane) { return None; }
        let peer = peer_lane_s(lane);
        let key = self.next_round.get();
        self.round_in[lane].set(Some(key));
        if self.round_in[peer].get() == Some(key) {
            self.next_round.set(key.wrapping_add(1));
            self.round_in[lane].set(None);
            self.round_in[peer].set(None);
        }
        Some(key)
    }

    fn round_released(&self, lane: usize, key: u64) -> bool {
        self.next_round.get() != key || !self.running(lane)
    }

    fn skip_key(&self) -> Option<(u64, usize)> { self.skip.get().map(|(key, _)| key) }

    fn consume_skip(&self, key: (u64, usize)) {
        if let Some((stored, left)) = self.skip.get() {
            if stored == key { self.skip.set(if left <= 1 { None } else { Some((stored, left - 1)) }); }
        }
    }

    fn set_skip(&self, key: (u64, usize)) {
        if self.skip.get().map(|(stored, _)| stored) != Some(key) { self.skip.set(Some((key, 2))); }
    }

    /// One non-blocking poll of `lane`'s arrival. The caller stores the arrival
    /// itself (so a timeout can withdraw it) and re-polls while [`Try::Wait`].
    fn try_arrive(&self, lane: usize, arrival: &Rc<Arrival>) -> Try {
        if !self.running(lane) { return Try::Solo; }
        let seq_key = (arrival.round, arrival.layer);
        if self.skip_key() == Some(seq_key) {
            self.consume_skip(seq_key);
            return Try::Solo;
        }
        if let Some(leader) = self.leader.get() {
            if (leader.round, leader.layer) == seq_key {
                if leader.lane as usize != lane { return Try::Follower(leader.seq); }
                // The leader takes both arrivals and leaves this call; a
                // re-poll here means the slot changed underneath it.
                return Try::Wait;
            }
        }
        self.arrival[lane].replace(Some(arrival.clone()));
        let peer = peer_lane_s(lane);
        let Some(other) = self.arrival[peer].borrow().clone() else { return Try::Wait; };
        if (other.round, other.layer) != seq_key { return Try::Wait; }
        if arrival.rows.saturating_add(other.rows) > self.max_rows {
            // One request cannot carry both waves; both lanes send their own.
            Self::bump(&self.fallback_capacity);
            self.set_skip(seq_key);
            self.consume_skip(seq_key);
            self.arrival[lane].replace(None);
            self.arrival[peer].replace(None);
            return Try::Solo;
        }
        let seq = self.next_seq.get().wrapping_add(1);
        self.next_seq.set(seq);
        self.leader.set(Some(LeaderKey { seq, lane: lane as u8, round: arrival.round, layer: arrival.layer }));
        self.arrival[lane].replace(None);
        self.arrival[peer].replace(None);
        Try::Leader(other, seq)
    }

    fn withdraw(&self, lane: usize) { self.arrival[lane].replace(None); }

    fn publish_shared(&self, lane: usize, seq: u64, value: Result<CuteafdDeviceBuffer, String>) {
        self.shared[lane].replace(Some((seq, value)));
    }

    fn take_shared(&self, lane: usize, seq: u64) -> Option<Result<CuteafdDeviceBuffer, String>> {
        let current = matches!(self.shared[lane].borrow().as_ref(),
            Some((stored, _)) if *stored == seq);
        if current { self.shared[lane].borrow_mut().take().map(|(_, value)| value) } else { None }
    }

    fn finish(&self, lane: usize, seq: u64, value: Result<(), String>) {
        self.finished[lane].replace(Some((seq, value)));
    }

    fn take_finished(&self, lane: usize, seq: u64) -> Option<Result<(), String>> {
        let current = matches!(self.finished[lane].borrow().as_ref(),
            Some((stored, _)) if *stored == seq);
        if current { self.finished[lane].borrow_mut().take().map(|(_, value)| value) } else { None }
    }
}

const fn peer_lane_s(lane: usize) -> usize { 1 - lane }

/// One lane loop's presence; dropping it (a return, an error or cancellation)
/// releases the peer's gate and joins for the rest of the call.
pub(crate) struct Participant {
    state: Rc<JoinState>,
    lane: usize,
}

impl JoinState {
    /// Yield until this lane's peer reaches the same layer of the same round
    /// (up to [`JOIN_TIMEOUT`]) and hand the union to the second arriver.
    /// Device-free: the transport work happens in `dispatch_merged`/
    /// `finish_leader`, so this loop is exercised by unit tests on a runtime.
    async fn join(self: &Rc<Self>, lane: usize, arrival: Rc<Arrival>, layer: usize) -> Joined {
        let deadline = Instant::now() + JOIN_TIMEOUT;
        loop {
            match self.try_arrive(lane, &arrival) {
                Try::Solo => {
                    self.withdraw(lane);
                    return Joined::Solo;
                }
                Try::Leader(peer, seq) => {
                    debug_assert_eq!(peer.layer, layer, "merged wave peer layer differs");
                    let merged = self.merges.get().wrapping_add(1);
                    self.merges.set(merged);
                    if merged % 512 == 0 {
                        tracing::info!(merged, fallbacks = self.fallbacks.get(),
                            "V4.1 decoded merged same-layer waves");
                    }
                    return Joined::Leader(LeaderRole { state: self.clone(), seq,
                        lane, peer, completed: Cell::new(false) });
                }
                Try::Follower(seq) => return Joined::Follower(FollowerRole {
                    state: self.clone(), seq, lane, completed: Cell::new(false) }),
                Try::Wait => {
                    if !self.running(lane) || Instant::now() > deadline {
                        if Instant::now() > deadline {
                            Self::bump(&self.fallbacks);
                            tracing::warn!(lane, layer, "V4.1 lane merge found no peer at this layer; per-lane waves");
                        }
                        self.withdraw(lane);
                        self.disable();
                        return Joined::Solo;
                    }
                    tokio::task::yield_now().await;
                }
            }
        }
    }
}

impl Drop for Participant {
    fn drop(&mut self) {
        self.state.present[self.lane].set(false);
        self.state.disable();
    }
}

/// A lane that won the join: it sends the union and reduces both halves.
pub(crate) struct LeaderRole {
    state: Rc<JoinState>,
    seq: u64,
    lane: usize,
    peer: Rc<Arrival>,
    completed: Cell<bool>,
}

impl LeaderRole {
    fn complete(&self, result: Result<(), String>) {
        if self.completed.replace(true) { return; }
        self.state.finish(peer_lane_s(self.lane), self.seq, result);
    }
}

impl Drop for LeaderRole {
    fn drop(&mut self) {
        self.complete(Err("merged wave leader ended before reducing the peer".into()));
        self.state.disable();
    }
}

/// A lane that handed its wave to the peer's request.
pub(crate) struct FollowerRole {
    state: Rc<JoinState>,
    seq: u64,
    lane: usize,
    completed: Cell<bool>,
}

impl FollowerRole {
    fn complete(&self) { self.completed.set(true); }
}

impl Drop for FollowerRole {
    fn drop(&mut self) {
        if self.completed.get() { return; }
        self.state.publish_shared(self.lane, self.seq,
            Err("merged wave follower ended before publishing its shared contribution".into()));
        self.state.disable();
    }
}

/// What one lane's dispatch point returns.
pub(crate) enum Joined {
    Solo,
    Leader(LeaderRole),
    Follower(FollowerRole),
}

/// The leader's in-flight union wave.
pub(crate) struct Merged {
    ticket: crate::shared::spark_waves::WaveTicket,
    leader: LeaderRole,
    own_rows: u32,
    peer_rows: u32,
    stream: *mut std::ffi::c_void,
    device: i32,
}

/// Lazily allocated merge-owned device storage: the union staging sources and
/// the two per-lane reduce outputs (each at the decode capacity).
struct Devices<'a> {
    library: &'a NativeLibrary,
    max_rows: u32,
    device: i32,
    union: RefCell<Option<Union<'a>>>,
    outputs: RefCell<Option<[DeviceAllocation<'a>; 2]>>,
    /// One ordering event per lane, re-recorded by that lane's follower
    /// arrival; the leader's stream waits on it before copying peer sources.
    events: RefCell<Option<[*mut std::ffi::c_void; 2]>>,
}

struct Union<'a> {
    ids: DeviceAllocation<'a>,
    gates: DeviceAllocation<'a>,
    wire: DeviceAllocation<'a>,
}

impl<'a> Devices<'a> {
    fn device(&self) -> crate::shared::memory::device::Device<'a> {
        crate::shared::memory::device::Device { library: self.library, id: self.device }
    }

    fn allocate(&self) -> Result<()> {
        if self.union.borrow().is_some() { return Ok(()); }
        let rows = self.max_rows as usize;
        let wire = rows.checked_mul(cuteafd_transport::expert::V41_PARTIAL_ROW_BYTES as usize)
            .context("merged wave staging overflow")?;
        let routes = rows.checked_mul(24).context("merged wave route staging overflow")?;
        let device = self.device();
        let union = device.run(|| Ok(Union {
            ids: DeviceAllocation::new(self.library, routes, Tag::workspace("v41/lane-merge/ids"))?,
            gates: DeviceAllocation::new(self.library, routes, Tag::workspace("v41/lane-merge/gates"))?,
            wire: DeviceAllocation::new(self.library, wire, Tag::workspace("v41/lane-merge/wire"))?,
        }))?;
        self.union.replace(Some(union));
        Ok(())
    }

    /// This lane's ordering event, created on first use on the merge device.
    fn event(&self, lane: usize) -> Result<*mut std::ffi::c_void> {
        if self.events.borrow().is_none() {
            let device = self.device();
            let events: [*mut std::ffi::c_void; 2] = device.run(|| {
                let events = [0, 1].map(|_| self.library.cuda_event_create_ordering())
                    .into_iter().collect::<Result<Vec<_>>>()?;
                events.try_into().map_err(|_| anyhow::anyhow!("merged event pair"))
            })?;
            self.events.replace(Some(events));
        }
        Ok(self.events.borrow().as_ref().expect("created above")[lane])
    }

    fn outputs(&self) -> Result<std::cell::Ref<'_, [DeviceAllocation<'a>; 2]>> {
        if self.outputs.borrow().is_none() {
            let bytes = (self.max_rows as usize).checked_mul(10240).context("merged output overflow")?;
            let device = self.device();
            let outputs: [DeviceAllocation<'a>; 2] = device.run(|| {
                let outputs = [0, 1].map(|lane| DeviceAllocation::new(self.library, bytes,
                    Tag::workspace(if lane == 0 { "v41/lane-merge/out0" } else { "v41/lane-merge/out1" })))
                    .into_iter().collect::<Result<Vec<_>>>()?;
                outputs.try_into().map_err(|_| anyhow::anyhow!("merged output pair"))
            })?;
            self.outputs.replace(Some(outputs));
        }
        Ok(std::cell::Ref::map(self.outputs.borrow(), |outputs| outputs.as_ref().unwrap()))
    }
}

fn view(buffer: CuteafdDeviceBuffer, rows: u32) -> Result<CuteafdDeviceBuffer> {
    let bytes = (rows as usize).checked_mul(10240).context("merged output extent overflow")?;
    ensure!(bytes <= buffer.bytes, "merged output plane is shorter than {rows} rows");
    Ok(CuteafdDeviceBuffer { bytes, ..buffer })
}

impl<'a> LaneMerge<'a> {
    /// Stop merging for the rest of the call (a configuration this lane
    /// cannot merge, e.g. a two-RTX TP2 shared expert).
    pub(crate) fn disable(&self) {
        JoinState::bump(&self.state.fallback_config);
        self.state.disable();
    }

    /// Reset the call's gate and hand-over slots (`independent::run`).
    pub(crate) fn call_start(&self, two_lanes: bool) { self.state.call_start(two_lanes); }

    /// This lane loop's presence for one decode call.
    pub(crate) fn participant(&self) -> Participant {
        Participant { state: self.state.clone(), lane: self.lane as usize }
    }

    /// Wait for the peer at the top of a round (a no-op when ungated), so the
    /// lanes enter the same round together and every layer's join can meet.
    pub(crate) async fn round_enter(&self, lane_round: u64) {
        let lane = self.lane as usize;
        let Some(key) = self.state.round_enter(lane) else { return; };
        let deadline = Instant::now() + GATE_TIMEOUT;
        while !self.state.round_released(lane, key) {
            if Instant::now() > deadline {
                tracing::warn!(lane, lane_round, "V4.1 lane round gate timed out; per-lane waves");
                self.state.disable();
                break;
            }
            tokio::task::yield_now().await;
        }
        self.round.set(Some(key));
    }

    /// Record one layer's router-ready time for the skew diagnostic.
    pub(crate) fn observe(&self, layer: usize) {
        if !self.stats.borrow().enabled { return; }
        self.stats.borrow_mut().sample(self.lane as usize, layer);
    }

    /// Announce this lane's remote layer and wait up to [`JOIN_TIMEOUT`] for
    /// the peer at the same layer of the same round.
    ///
    /// # Safety
    /// The router output was produced on `routed.stream` and stays unchanged
    /// until the wave it feeds is reduced (or the link resets).
    pub(crate) async unsafe fn arrive(&self, routed: &RouterOutput<'_>, rows: &[ExpertRow],
        placement: u64) -> Result<Joined> {
        if !self.state.running(self.lane as usize) {
            // Count the first layer after the merge was lost, not every layer
            // of the rest of the call.
            if self.state.merge && !self.state.disabled.get() {
                JoinState::bump(&self.state.fallback_peer);
            }
            return Ok(Joined::Solo);
        }
        let Some(round) = self.round.get() else { return Ok(Joined::Solo); };
        ensure!(rows.len() == routed.rows as usize, "merged wave rows differ from the router output");
        routed.binding()?;
        let (layout, sources) = routed.wave_sources()?;
        // The pass runs under the stage chain: the router's completion is
        // recorded on its stream, not waited for on the host. Publish an event
        // the leader's staging stream can wait on instead of serialising.
        let router_event = self.devices.event(self.lane as usize)?;
        unsafe { self.devices.library.cuda_event_record(router_event, routed.stream)?; }
        let arrival = Rc::new(Arrival {
            round,
            layer: routed.layer,
            rows: routed.rows,
            layout,
            sources,
            descriptor: Rc::new(rows.to_vec()),
            nvfp4: routed.request_nvfp4(),
            placement,
            router_event,
        });
        Ok(self.state.join(self.lane as usize, arrival, routed.layer).await)
    }

    /// Stage both lanes' route planes into the union buffers and send one
    /// request on this lane's link.
    ///
    /// # Safety
    /// The router output and the peer's staged sources are complete on the
    /// device (host-ordered decode passes, checked in [`Self::arrive`]) and
    /// stay unchanged until the returned wave is reduced or the link resets.
    pub(crate) unsafe fn dispatch_merged(&self, transport: &mut crate::families::deepseek_v41::v41_experts::coordinator::NativeTp4Wave<'_>,
        leader: LeaderRole, routed: &RouterOutput<'_>, rows: &[ExpertRow], placement: u64) -> Result<Merged> {
        let peer = leader.peer.clone();
        let layer = routed.layer;
        ensure!(peer.layer == layer && peer.placement == placement
            && peer.nvfp4 == routed.request_nvfp4(),
            "merged wave peer request differs from this layer");
        let own_rows = routed.rows;
        ensure!(own_rows > 0 && peer.rows > 0, "merged wave has an empty half");
        let union_rows = own_rows.checked_add(peer.rows).context("merged wave row overflow")?;
        ensure!(union_rows <= self.devices.max_rows,
            "merged wave of {union_rows} rows exceeds the decode capacity {}", self.devices.max_rows);
        let (dtype, width) = request_hidden_format(routed.request_nvfp4());
        let layout = RouteStaging::new(union_rows as usize, 6, width)?;
        let (own_layout, own_sources) = routed.wave_sources()?;
        ensure!(own_layout.route_bytes == own_rows as usize * 24
            && own_sources[0].bytes >= own_layout.route_bytes
            && own_sources[1].bytes >= own_layout.route_bytes
            && own_sources[2].bytes >= own_layout.wire_bytes,
            "merged wave own staging extent differs");
        ensure!(peer.sources[0].bytes >= peer.layout.route_bytes
            && peer.sources[1].bytes >= peer.layout.route_bytes
            && peer.sources[2].bytes >= peer.layout.wire_bytes,
            "merged wave peer staging extent differs");
        self.devices.allocate()?;
        let (exchange, stream, device) = transport.lane_exchange()?;
        ensure!(device == self.devices.device && peer.sources[0].device_id == device
            && own_sources[0].device_id == device,
            "merged wave staging device differs");
        let start = std::time::Instant::now();
        let ticket = {
            let union_ref = self.devices.union.borrow();
            let union = union_ref.as_ref().context("merged wave staging missing")?;
            ensure!(union.ids.buffer.bytes >= layout.route_bytes && union.gates.buffer.bytes >= layout.route_bytes
                && union.wire.buffer.bytes >= layout.wire_bytes,
                "merged wave staging buffers are short");
            let bytes = |base: CuteafdDeviceBuffer, offset: usize, extent: usize| CuteafdDeviceBuffer {
                ptr: unsafe { base.ptr.cast::<u8>().add(offset).cast() }, bytes: extent, ..base };
            // Order the copies after both lanes' router outputs: this lane's
            // through its stage chain, the peer's through the event it
            // recorded when it published its arrival.
            // SAFETY: `stream` is this link's staging stream on the same device
            // as the peer's event; the copies read only completed sources.
            unsafe {
                crate::shared::memory::chain::join(self.devices.library, stream)?;
                self.devices.library.cuda_stream_wait_event(stream, peer.router_event)?;
            }
            let own_route = own_layout.route_bytes;
            let peer_route = peer.layout.route_bytes;
            let own_wire = own_layout.wire_bytes;
            let peer_wire = peer.layout.wire_bytes;
            let ids = union.ids.buffer;
            let gates = union.gates.buffer;
            let wire = union.wire.buffer;
            // SAFETY: every target and source is a live device range of this
            // device; the copies precede the request staging on `stream`.
            unsafe {
                self.devices.library.copy_d2d_async(bytes(ids, 0, own_route), own_sources[0], own_route, stream)?;
                self.devices.library.copy_d2d_async(bytes(ids, own_route, peer_route), peer.sources[0], peer_route, stream)?;
                self.devices.library.copy_d2d_async(bytes(gates, 0, own_route), own_sources[1], own_route, stream)?;
                self.devices.library.copy_d2d_async(bytes(gates, own_route, peer_route), peer.sources[1], peer_route, stream)?;
                self.devices.library.copy_d2d_async(bytes(wire, 0, own_wire), own_sources[2], own_wire, stream)?;
                self.devices.library.copy_d2d_async(bytes(wire, own_wire, peer_wire), peer.sources[2], peer_wire, stream)?;
            }
            let mut descriptors = Vec::with_capacity(union_rows as usize);
            for (index, row) in rows.iter().chain(peer.descriptor.iter()).enumerate() {
                ensure!(row.request_id != 0, "merged wave row has no request id");
                descriptors.push(cuteafd_transport::ExpertProtocolV2RowDescriptor {
                    row_id: index as u64,
                    source_kind: row.kind,
                    source_request_id: row.request_id,
                    token_position: row.position,
                    route_offset: index as u32 * 6,
                    route_count: 6,
                });
            }
            let id = next_request_id()?;
            let count = union_rows;
            let layer = layer as u32;
            ensure!(id != 0 && count > 0, "merged wave request identity differs");
            let padded: Vec<usize> = rows.iter().chain(peer.descriptor.iter()).enumerate()
                .filter_map(|(index, row)| row.padded.then_some(index))
                .collect();
            let build: crate::shared::spark_waves::BuildRequest = Box::new(move |mut routes, wire| {
                mask_padded_routes(&mut routes, &padded)?;
                let mut request = cuteafd_transport::ExpertProtocolV2Request::new_bytes(id, placement,
                    layer, 5120, dtype, descriptors, routes, wire)?;
                request.header.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                cuteafd_transport::expert::BackboneRequest::validate_owned(&request, count)?;
                Ok(request)
            });
            let combined = crate::shared::spark_waves::combined_reply_eligible(
                rows.iter().chain(peer.descriptor.iter()).map(|row| (row.request_id,
                    row.kind == cuteafd_transport::ExpertV2SourceKind::Prefill)));
            // SAFETY: the copies above are ordered on `stream` before the
            // staging copies that `send` queues on the same stream.
            unsafe { exchange.send(union_rows as usize, exchange.compact_payload(union_rows as usize),
                layout, [ids, gates, wire], stream, combined, build)? }
        };
        tracing::debug!(target: "cuteafd::timing", lane = self.lane, layer,
            own_rows, peer_rows = peer.rows, union_rows,
            stage_us = start.elapsed().as_micros() as u64, "merged lane wave dispatched");
        Ok(Merged { ticket, leader, own_rows, peer_rows: peer.rows, stream, device })
    }

    /// Land the union wave, reduce this lane's rows with `own_shared` and the
    /// peer's rows with the peer's shared contribution, then consume the slot.
    ///
    /// # Safety
    /// `own_shared` is this lane's completed shared contribution for exactly
    /// the own rows; the peer's is published by [`Self::finish_follower`]'s
    /// caller before it waits.
    pub(crate) async unsafe fn finish_leader<'t>(&self,
        transport: &'t mut crate::families::deepseek_v41::v41_experts::coordinator::NativeTp4Wave<'_>,
        merged: Merged, own_shared: CuteafdDeviceBuffer, binding: QueryBinding) -> Result<crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput<'t>> {
        let lane = merged.leader.lane;
        let peer_lane = peer_lane_s(lane);
        let own_rows = merged.own_rows;
        let peer_rows = merged.peer_rows;
        let result: Result<crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput<'t>> = async {
            ensure!(own_shared.device_id == merged.device, "merged wave shared device differs");
            ensure!(own_shared.bytes >= own_rows as usize * 10240, "merged wave own shared extent differs");
            let outputs = self.devices.outputs()?;
            let own_out = view(outputs[lane].buffer, own_rows)?;
            let peer_out = view(outputs[peer_lane].buffer, peer_rows)?;
            let (exchange, stream, device) = transport.lane_exchange()?;
            ensure!(device == merged.device && stream == merged.stream,
                "merged wave transport changed between dispatch and reduce");
            let slot = merged.ticket.slot();
            // This lane's own shared contribution is ordered on its stage
            // chain (no host wait): join it before the reduce reads it.
            // SAFETY: `stream` is this link's own stream on the chain's device.
            unsafe { crate::shared::memory::chain::join(self.devices.library, stream)?; }
            // SAFETY: the wave was dispatched on this link and is the oldest
            // outstanding; both outputs are merge-owned planes of the device.
            unsafe { exchange.land(merged.ticket, stream)?; }
            // SAFETY: own shared was completed in this lane's stream order.
            unsafe { exchange.reduce_from(slot, 0, own_shared.ptr.cast(), own_out.ptr.cast(),
                own_rows as usize, stream)?; }
            let peer_shared = self.wait_shared(peer_lane, merged.leader.seq).await?;
            ensure!(peer_shared.device_id == merged.device
                && peer_shared.bytes >= peer_rows as usize * 10240,
                "merged wave peer shared extent differs");
            // SAFETY: the follower host-completed its shared contribution
            // before publishing it, and the reply planes are still consumed.
            unsafe { exchange.reduce_from(slot, own_rows as usize, peer_shared.ptr.cast(),
                peer_out.ptr.cast(), peer_rows as usize, stream)?; }
            unsafe { exchange.consumed(slot, stream)?; }
            let mut output = own_out;
            output.bytes = own_rows as usize * 10240;
            // The pass is host-ordered (arrive refused otherwise): its next
            // layer reads both reduces only after this wait.
            unsafe { self.devices.library.cuda_stream_synchronize(stream)?; }
            merged.leader.complete(Ok(()));
            Ok(crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput::from_parts(
                output, binding))
        }.await;
        if let Err(error) = &result {
            merged.leader.complete(Err(format!("{error:#}")));
            self.state.disable();
        }
        result
    }

    /// Publish this lane's shared contribution, wait for the leader's reduce,
    /// and return this lane's FFN output plane.
    pub(crate) async unsafe fn finish_follower<'t>(&self, mut follower: FollowerRole,
        own_shared: CuteafdDeviceBuffer, binding: QueryBinding, rows: u32)
        -> Result<crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput<'t>> {
        self.state.publish_shared(follower.lane, follower.seq, Ok(own_shared));
        let lane = follower.lane;
        let result: Result<Option<()>> = async {
            let deadline = Instant::now() + COMPLETE_TIMEOUT;
            loop {
                if let Some(done) = self.state.take_finished(lane, follower.seq) {
                    return match done {
                        Ok(()) => Ok(Some(())),
                        Err(error) => anyhow::bail!("merged wave leader failed: {error}"),
                    };
                }
                if !self.state.present[peer_lane_s(lane)].get() {
                    anyhow::bail!("merged wave leader left the decode call");
                }
                if Instant::now() > deadline {
                    anyhow::bail!("merged wave leader did not reduce the peer rows");
                }
                tokio::task::yield_now().await;
            }
        }.await;
        let result = match result {
            Ok(_) => {
                let outputs = self.devices.outputs()?;
                let output = view(outputs[lane].buffer, rows)?;
                follower.complete();
                Ok(crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput::from_parts(
                    output, binding))
            }
            Err(error) => Err(error),
        };
        result
    }

    async fn wait_shared(&self, lane: usize, seq: u64) -> Result<CuteafdDeviceBuffer> {
        let deadline = Instant::now() + COMPLETE_TIMEOUT;
        loop {
            if let Some(value) = self.state.take_shared(lane, seq) {
                return match value {
                    Ok(buffer) => Ok(buffer),
                    Err(error) => anyhow::bail!("merged wave peer failed: {error}"),
                };
            }
            if !self.state.present[lane].get() {
                anyhow::bail!("merged wave peer left the decode call");
            }
            if Instant::now() > deadline {
                anyhow::bail!("merged wave peer did not publish its shared contribution");
            }
            tokio::task::yield_now().await;
        }
    }
}

impl Drop for Devices<'_> {
    fn drop(&mut self) {
        if let Some(events) = self.events.get_mut() {
            for &event in events.iter() {
                // SAFETY: the event was created by this library and every
                // stream that recorded or waits on it has been drained (the
                // owning pass's chain and the lane merge synchronize).
                if let Err(error) = unsafe { self.library.cuda_event_destroy(event) } {
                    tracing::warn!(%error, "draining V4.1 lane-merge event");
                }
            }
        }
    }
}

impl Drop for LaneMerge<'_> {
    fn drop(&mut self) {
        // Only the last handle writes the call's histogram.
        if Rc::strong_count(&self.stats) > 1 { return; }
        let state = &self.state;
        tracing::info!(merges = state.merges.get(), fallback_capacity = state.fallback_capacity.get(),
            fallback_timeout = state.fallbacks.get(), fallback_peer = state.fallback_peer.get(),
            fallback_config = state.fallback_config.get(), "V4.1 lane merge engagement");
        if let Err(error) = self.stats.borrow_mut().publish(Some(state)) {
            tracing::warn!(%error, "V4.1 lane-skew report failed");
        }
    }
}

/// Lane-skew histogram (`CUTEAFD_DIAG_V41_LANE_SKEW`): how far apart the two
/// lanes reach layer L's dispatch, and how many layers apart they are at each
/// sample. Pairing is the later sample of a same-layer pair within
/// [`SKEW_PAIR_WINDOW`]; gaps are signed `peer - own` layers, bucketed by
/// magnitude with the direction counted separately.
pub(crate) struct Skew {
    enabled: bool,
    samples: u64,
    pairs: u64,
    delta_us: [u64; 9],
    delta_sum_us: u64,
    delta_max_us: u64,
    gap: [u64; 8],
    gap_far: u64,
    /// The same gaps modulo the 40-layer round: an unsynchronised pair at
    /// layers 38 and 2 is 4 apart, not 36.
    gap_wrapped: [u64; 8],
    gap_wrapped_far: u64,
    /// Same-layer samples: `[peer_ahead, peer_behind]`.
    gap_direction: [u64; 2],
    last: [Option<(usize, Instant, u64)>; 2],
    paired: [u64; 2],
    serial: u64,
    writer: Option<std::io::BufWriter<std::fs::File>>,
}

const DELTA_BUCKETS_US: [u64; 8] = [25, 50, 100, 200, 400, 800, 1600, 3200];
const GAP_BUCKETS: [u32; 7] = [0, 1, 2, 4, 8, 16, 32];
/// Routed layers per round, for the modular layer distance.
const LAYERS: usize = 40;

impl Skew {
    fn new(enabled: bool) -> Result<Self> {
        let writer = if !enabled { None } else {
            std::env::var_os("CUTEAFD_PROFILE_DIR").map(|directory| -> Result<_> {
                let host = std::env::var("CUTEAFD_PROFILE_HOST").or_else(|_| std::env::var("HOSTNAME"))
                    .unwrap_or_else(|_| "unknown".into());
                let host: String = host.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect();
                let path = std::path::Path::new(&directory).join(format!("lane-skew-{host}.json"));
                Ok(std::io::BufWriter::new(std::fs::File::create(path)?))
            }).transpose()?
        };
        Ok(Self { enabled, samples: 0, pairs: 0, delta_us: [0; 9], delta_sum_us: 0, delta_max_us: 0,
            gap: [0; 8], gap_far: 0, gap_wrapped: [0; 8], gap_wrapped_far: 0,
            gap_direction: [0; 2], last: [None, None], paired: [0, 0], serial: 0, writer })
    }

    fn sample(&mut self, lane: usize, layer: usize) {
        self.serial = self.serial.wrapping_add(1);
        let serial = self.serial;
        let now = Instant::now();
        let peer = 1 - lane;
        if let Some((peer_layer, peer_at, peer_serial)) = self.last[peer] {
            let gap = layer as i64 - peer_layer as i64;
            let magnitude = gap.unsigned_abs() as usize;
            let index = GAP_BUCKETS.iter().position(|&bound| magnitude <= bound as usize)
                .unwrap_or(GAP_BUCKETS.len());
            if index < self.gap.len() { self.gap[index] += 1; } else { self.gap_far += 1; }
            // Rounds are not synchronised before the merge: report the distance
            // around the round too (layers 38 and 2 are 4 apart, not 36).
            let modular = magnitude % LAYERS;
            let wrapped = modular.min(LAYERS - modular);
            let index = GAP_BUCKETS.iter().position(|&bound| wrapped <= bound as usize)
                .unwrap_or(GAP_BUCKETS.len());
            if index < self.gap_wrapped.len() { self.gap_wrapped[index] += 1; } else { self.gap_wrapped_far += 1; }
            // index 0: this lane is behind (the peer is ahead); 1: ahead.
            if gap != 0 { self.gap_direction[usize::from(gap > 0)] += 1; }
            // Count only the later sample of a same-layer pair, once.
            if layer == peer_layer && self.paired[peer] != peer_serial && self.paired[lane] != serial {
                let delta = now.saturating_duration_since(peer_at);
                if delta <= SKEW_PAIR_WINDOW {
                    let us = delta.as_micros() as u64;
                    let index = DELTA_BUCKETS_US.iter().position(|&bound| us < bound).unwrap_or(DELTA_BUCKETS_US.len());
                    self.delta_us[index] += 1;
                    self.delta_sum_us = self.delta_sum_us.saturating_add(us);
                    self.delta_max_us = self.delta_max_us.max(us);
                    self.pairs += 1;
                    self.paired[peer] = peer_serial;
                    self.paired[lane] = serial;
                }
            }
        }
        self.samples += 1;
        self.last[lane] = Some((layer, now, serial));
        if self.enabled && self.samples % 256 == 0 {
            if let Err(error) = self.publish(None) { tracing::debug!(%error, "V4.1 lane-skew flush failed"); }
        }
    }

    fn report(&self) -> serde_json::Value {
        let delta_keys = ["lt25us", "lt50us", "lt100us", "lt200us", "lt400us", "lt800us",
            "lt1600us", "lt3200us", "ge3200us"];
        let mut delta = serde_json::Map::new();
        for (key, count) in delta_keys.iter().zip(self.delta_us) { delta.insert((*key).into(), count.into()); }
        let mut gap = serde_json::Map::new();
        for (key, count) in GAP_BUCKETS.iter().zip(self.gap) {
            gap.insert(format!("le{key}"), count.into());
        }
        gap.insert("ge33".into(), self.gap_far.into());
        let mut wrapped = serde_json::Map::new();
        for (key, count) in GAP_BUCKETS.iter().zip(self.gap_wrapped) {
            wrapped.insert(format!("le{key}"), count.into());
        }
        wrapped.insert("ge33".into(), self.gap_wrapped_far.into());
        serde_json::json!({
            "event": "v41_lane_skew",
            "samples": self.samples,
            "same_layer_pairs": self.pairs,
            "delta_us": delta,
            "delta_mean_us": if self.pairs == 0 { 0.0 } else { self.delta_sum_us as f64 / self.pairs as f64 },
            "delta_max_us": self.delta_max_us,
            "layer_gap_magnitude": gap,
            "layer_gap_wrapped": wrapped,
            "peer_ahead": self.gap_direction[0],
            "peer_behind": self.gap_direction[1],
            "pair_window_ms": SKEW_PAIR_WINDOW.as_millis() as u64,
        })
    }

    fn publish(&mut self, engagement: Option<&JoinState>) -> Result<()> {
        if !self.enabled { return Ok(()); }
        let mut report = self.report();
        if let Some(state) = engagement {
            report["engagement"] = serde_json::json!({
                "merged": state.merges.get(),
                "fallback_capacity": state.fallback_capacity.get(),
                "fallback_timeout": state.fallbacks.get(),
                "fallback_peer_gone": state.fallback_peer.get(),
                "fallback_config": state.fallback_config.get(),
            });
        }
        if let Some(writer) = self.writer.as_mut() {
            use std::io::{Seek, Write};
            writer.get_mut().set_len(0)?;
            writer.get_mut().rewind()?;
            serde_json::to_writer(&mut *writer, &report)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
        tracing::info!(samples = self.samples, pairs = self.pairs,
            delta_mean_us = report["delta_mean_us"].as_f64().unwrap_or(0.0),
            delta_max_us = self.delta_max_us, "V4.1 lane skew");
        if let Some(engagement) = report.get("engagement") {
            tracing::info!(engagement = %engagement, "V4.1 lane merge counters");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_transport::ExpertV2SourceKind;

    fn buffer(rows: u32) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), bytes: rows as usize * 24, device_id: 0, flags: 0 }
    }

    fn arrival(round: u64, layer: usize, rows: u32) -> Rc<Arrival> {
        Rc::new(Arrival {
            round, layer, rows,
            layout: RouteStaging::new(rows as usize, 6, 10240).unwrap(),
            sources: [buffer(rows); 3],
            descriptor: Rc::new((0..rows).map(|row| ExpertRow { request_id: 7 + row as u64,
                position: row as u64, kind: ExpertV2SourceKind::Decode, padded: false }).collect()),
            nvfp4: false,
            placement: 1,
            router_event: std::ptr::null_mut(),
        })
    }

    #[test]
    fn round_gate_releases_both_lanes_only_when_both_entered() {
        let state = JoinState::new(true, 64);
        state.call_start(true);
        let first = state.round_enter(0).expect("lane 0 gated");
        assert!(!state.round_released(0, first), "lane 0 waits alone");
        let second = state.round_enter(1).expect("lane 1 gated");
        assert_eq!(first, second, "one round key for both lanes");
        assert!(state.round_released(0, first));
        assert!(state.round_released(1, second));
        // The next round repeats the same hand-over, with a fresh key.
        let next0 = state.round_enter(0).unwrap();
        assert_ne!(next0, first);
        assert!(!state.round_released(0, next0));
        let next1 = state.round_enter(1).unwrap();
        assert_eq!(next0, next1);
    }

    #[test]
    fn gate_is_ungated_when_the_peer_left_or_merge_is_off() {
        let state = JoinState::new(true, 64);
        state.call_start(true);
        state.present[1].set(false);
        assert_eq!(state.round_enter(0), None);
        let state = JoinState::new(false, 64);
        state.call_start(true);
        assert_eq!(state.round_enter(0), None);
    }

    #[test]
    fn second_arriver_leads_and_the_first_becomes_the_follower() {
        let state = JoinState::new(true, 64);
        state.call_start(true);
        let (a, b) = (arrival(0, 3, 12), arrival(0, 3, 10));
        assert!(matches!(state.try_arrive(0, &a), Try::Wait));
        let Try::Leader(peer, seq) = state.try_arrive(1, &b) else { panic!("lane 1 must lead: the peer is already waiting") };
        assert_eq!(peer.rows, 12, "the leader sees the waiting lane's arrival");
        assert!(matches!(state.try_arrive(0, &a), Try::Follower(found) if found == seq));
        // The join's shared contribution and completion are keyed by sequence.
        assert!(state.take_shared(0, seq).is_none(), "nothing published yet");
        state.publish_shared(0, seq, Ok(buffer(12)));
        let shared = state.take_shared(0, seq).expect("published contribution");
        assert!(shared.is_ok());
        assert!(state.take_shared(0, seq).is_none(), "a contribution is taken once");
        state.finish(0, seq, Ok(()));
        assert!(matches!(state.take_finished(0, seq), Some(Ok(()))));
    }

    #[test]
    fn an_over_capacity_union_sends_both_lanes_separately_once() {
        let state = JoinState::new(true, 64);
        state.call_start(true);
        let (a, b) = (arrival(0, 5, 40), arrival(0, 5, 40));
        assert!(matches!(state.try_arrive(0, &a), Try::Wait));
        assert!(matches!(state.try_arrive(1, &b), Try::Solo));
        assert!(matches!(state.try_arrive(0, &a), Try::Solo), "the waiting lane falls back at once");
        assert!(state.skip_key().is_none(), "both lanes consumed the skip");
        assert!(matches!(state.try_arrive(1, &b), Try::Wait), "the next layer's join is fresh");
    }

    #[test]
    fn a_peer_at_another_layer_or_round_is_waited_for_then_times_out() {
        let state = JoinState::new(true, 64);
        state.call_start(true);
        let (a, b) = (arrival(0, 4, 8), arrival(1, 4, 8));
        assert!(matches!(state.try_arrive(0, &a), Try::Wait));
        assert!(matches!(state.try_arrive(1, &b), Try::Wait), "different round keys cannot merge");
        state.disable();
        assert!(matches!(state.try_arrive(0, &a), Try::Solo));
    }

    #[test]
    fn a_returned_lane_disables_the_merge_and_releases_waiters() {
        let state = Rc::new(JoinState::new(true, 64));
        state.call_start(true);
        let participant = Participant { state: state.clone(), lane: 1 };
        drop(participant);
        assert!(!state.running(0));
        assert_eq!(state.round_enter(0), None);
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().build().unwrap()
    }

    #[test]
    fn join_hands_one_union_to_the_second_arriver_on_a_runtime() {
        let state = Rc::new(JoinState::new(true, 64));
        state.call_start(true);
        let (a, b) = (arrival(0, 6, 8), arrival(0, 6, 8));
        let (ra, rb) = runtime().block_on(async { tokio::join!(state.join(0, a, 6), state.join(1, b, 6)) });
        let (leader, follower) = match (ra, rb) {
            (Joined::Follower(f), Joined::Leader(l)) | (Joined::Leader(l), Joined::Follower(f)) => (l, f),
            _ => panic!("exactly one lane leads and the other follows"),
        };
        assert_eq!(state.merges.get(), 1);
        // The follower publishes its shared contribution, the leader takes it
        // by the same merge sequence, completes, and releases the follower.
        state.publish_shared(follower.lane, follower.seq, Ok(buffer(8)));
        assert!(state.take_shared(leader.lane ^ 1, leader.seq).is_some());
        leader.complete(Ok(()));
        assert!(matches!(state.take_finished(follower.lane, follower.seq), Some(Ok(()))));
        follower.complete();
    }

    #[test]
    fn join_on_a_runtime_falls_back_per_lane_when_the_union_is_too_wide() {
        let state = Rc::new(JoinState::new(true, 64));
        state.call_start(true);
        let (a, b) = (arrival(0, 7, 40), arrival(0, 7, 40));
        let (ra, rb) = runtime().block_on(async { tokio::join!(state.join(0, a, 7), state.join(1, b, 7)) });
        assert!(matches!(ra, Joined::Solo) && matches!(rb, Joined::Solo));
        assert_eq!(state.merges.get(), 0);
        assert!(state.running(0), "one wide layer does not disable the merge");
    }

    #[test]
    fn join_without_a_peer_falls_back_after_the_window() {
        let state = Rc::new(JoinState::new(true, 64));
        state.call_start(true);
        let a = arrival(0, 9, 8);
        assert!(matches!(runtime().block_on(state.join(0, a, 9)), Joined::Solo));
        assert_eq!(state.fallbacks.get(), 1);
        assert!(!state.running(0), "a missed join disables the merge for the call");
    }

    #[test]
    fn skew_pairs_same_layer_samples_and_records_layer_gaps() {
        let mut skew = Skew::new(false).unwrap();
        skew.sample(0, 3);
        skew.sample(1, 3);
        assert_eq!(skew.pairs, 1, "the later same-layer sample pairs");
        assert_eq!(skew.delta_us.iter().sum::<u64>(), 1);
        skew.sample(1, 30);
        assert_eq!(skew.gap.iter().sum::<u64>(), 2,
            "the same-layer pair and the third sample each record a gap");
        // The modular distance turns a 38-2 wrap into 4 layers apart.
        skew.sample(0, 38);
        skew.sample(1, 2);
        assert_eq!(skew.gap_wrapped.iter().sum::<u64>() + skew.gap_wrapped_far,
            skew.gap.iter().sum::<u64>() + skew.gap_far,
            "every gap sample is also bucketed around the round");
        assert!(skew.gap_wrapped[3] > 0, "the 38/2 pair wraps to 4 layers");
        // A sample only pairs once: repeating the same layer without a new
        // peer sample does not double count.
        skew.sample(0, 3);
        skew.sample(1, 3);
        assert_eq!(skew.pairs, 2);
    }
}
