//! Coordinator-side phase gate for the two decode exchange workers.
//!
//! A gated worker acquires the permit immediately before `Backend::post` and
//! holds it until every rank's reply has landed (`Backend::poll` true and
//! `publish`), so only one lane's Spark wave is in flight at a time. Staging
//! copies run on the lane stream before `try_acquire`; no lock is held across
//! post/poll or device waits.
//!
//! `LanePhaseGate` is a small atomic state machine. `try_acquire` is
//! non-blocking: a worker that cannot acquire registers a `WaitRegistration`
//! (RAII `waiting[lane]` flag) while it remains in its existing polling loop.
//! `LanePhasePermit` owns an `Arc` to the gate and releases the owner and flips
//! `next` to the peer in `Drop`, so cancellation, errors, timeouts and panics
//! cannot strand the other lane.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

const NO_OWNER: u8 = u8::MAX;

/// Shared handle passed to both decode exchange workers.
pub(crate) type PhaseHandle = Arc<LanePhaseGate>;

/// Per-gate counters and current state for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LanePhaseStats {
    pub(crate) enabled: bool,
    pub(crate) owner: Option<u8>,
    pub(crate) next: u8,
    pub(crate) waiting: [bool; 2],
    pub(crate) acquired: u64,
    pub(crate) released: u64,
    pub(crate) bypass: u64,
    pub(crate) last_wait_ns: u64,
}

impl std::fmt::Debug for LanePhaseGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanePhaseGate")
            .field("stats", &self.snapshot())
            .finish()
    }
}

/// A process-shared, two-lane post/reply gate.
pub(crate) struct LanePhaseGate {
    enabled: AtomicBool,
    owner: AtomicU8,
    next: AtomicU8,
    waiting: [AtomicBool; 2],
    acquired: AtomicU64,
    released: AtomicU64,
    bypass: AtomicU64,
    last_wait_ns: AtomicU64,
}

/// RAII permit held from just before `Backend::post` until all rank replies
/// have landed. Dropping it releases the owner and hands `next` to the peer.
pub(crate) struct LanePhasePermit {
    /// `None` for the no-op permit returned by a disabled gate.
    gate: Option<PhaseHandle>,
    lane: u8,
}

/// RAII registration of a lane waiting at the post boundary.
///
/// Owns a cloned `Arc` so it can be kept in the worker loop without borrowing
/// the gate. Dropping it clears `waiting[lane]` on every exit path.
pub(crate) struct WaitRegistration {
    gate: PhaseHandle,
    lane: u8,
    started: Instant,
}

impl LanePhaseGate {
    /// Create a disabled gate. The scheduler enables it only for a decode
    /// round that selected staggered two-lane execution.
    pub(crate) fn new() -> PhaseHandle {
        Arc::new(Self {
            enabled: AtomicBool::new(false),
            owner: AtomicU8::new(NO_OWNER),
            next: AtomicU8::new(0),
            waiting: [AtomicBool::new(false), AtomicBool::new(false)],
            acquired: AtomicU64::new(0),
            released: AtomicU64::new(0),
            bypass: AtomicU64::new(0),
            last_wait_ns: AtomicU64::new(0),
        })
    }

    pub(crate) fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::SeqCst);
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    /// Try to take the phase for `lane` (0 or 1) without blocking.
    ///
    /// When enabled, succeeds only when no lane owns the phase and either the
    /// peer is not waiting or `next` names this lane. A lane never waits for a
    /// peer that has not staged a waiting wave. When disabled, returns a no-op
    /// bypass permit and touches only the bypass counter, so workers can call
    /// this unconditionally without deadlocking.
    ///
    /// This method does not register or clear waiting: while blocked the
    /// worker holds a [`WaitRegistration`] from [`Self::wait_registration`].
    pub(crate) fn try_acquire(self: &Arc<Self>, lane: u8) -> Option<LanePhasePermit> {
        if lane >= 2 {
            return None;
        }
        if !self.is_enabled() {
            self.bypass.fetch_add(1, Ordering::Relaxed);
            return Some(LanePhasePermit { gate: None, lane });
        }
        let peer = lane ^ 1;
        let peer_waiting = self.waiting[peer as usize].load(Ordering::SeqCst);
        let next = self.next.load(Ordering::SeqCst);
        if peer_waiting && next != lane {
            return None;
        }
        if self.owner.compare_exchange(NO_OWNER, lane, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            return None;
        }
        // Re-check after claiming: the peer may have registered its wait
        // between the pre-check and the CAS. Yield if fairness now says the
        // peer, not this lane, should post next.
        if self.waiting[peer as usize].load(Ordering::SeqCst)
            && self.next.load(Ordering::SeqCst) != lane
        {
            let _ = self.owner.compare_exchange(lane, NO_OWNER, Ordering::SeqCst, Ordering::SeqCst);
            return None;
        }
        self.acquired.fetch_add(1, Ordering::Relaxed);
        Some(LanePhasePermit { gate: Some(Arc::clone(self)), lane })
    }

    /// Register this lane as having a staged wave waiting at the gate. Hold
    /// the returned guard until the wave is posted, bypassed, cancelled,
    /// stopped or times out; dropping it clears `waiting[lane]`.
    pub(crate) fn wait_registration(self: &Arc<Self>, lane: u8) -> WaitRegistration {
        WaitRegistration::new(self, lane)
    }

    pub(crate) fn owner(&self) -> Option<u8> {
        match self.owner.load(Ordering::SeqCst) {
            NO_OWNER => None,
            lane => Some(lane),
        }
    }

    pub(crate) fn next_lane(&self) -> u8 {
        self.next.load(Ordering::SeqCst)
    }

    pub(crate) fn waiting(&self, lane: u8) -> bool {
        lane < 2 && self.waiting[lane as usize].load(Ordering::SeqCst)
    }

    pub(crate) fn snapshot(&self) -> LanePhaseStats {
        LanePhaseStats {
            enabled: self.is_enabled(),
            owner: self.owner(),
            next: self.next_lane(),
            waiting: [self.waiting(0), self.waiting(1)],
            acquired: self.acquired.load(Ordering::Relaxed),
            released: self.released.load(Ordering::Relaxed),
            bypass: self.bypass.load(Ordering::Relaxed),
            last_wait_ns: self.last_wait_ns.load(Ordering::Relaxed),
        }
    }
}

impl LanePhasePermit {
    pub(crate) fn lane(&self) -> u8 {
        self.lane
    }

    /// True for the no-op permit returned by a disabled gate.
    pub(crate) fn is_bypass(&self) -> bool {
        self.gate.is_none()
    }

    /// True while this permit actually owns the phase.
    pub(crate) fn is_held(&self) -> bool {
        self.gate.is_some()
    }
}

impl Drop for LanePhasePermit {
    fn drop(&mut self) {
        let Some(gate) = self.gate.take() else {
            return;
        };
        // Only the owning lane can release; compare_exchange also makes a
        // spurious double-drop or unexpected owner change harmless.
        if gate.owner.compare_exchange(self.lane, NO_OWNER, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            gate.next.store(self.lane ^ 1, Ordering::SeqCst);
            gate.released.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl WaitRegistration {
    pub(crate) fn new(gate: &PhaseHandle, lane: u8) -> Self {
        assert!(lane < 2, "lane phase gate lane must be 0 or 1");
        let gate = Arc::clone(gate);
        gate.waiting[lane as usize].store(true, Ordering::SeqCst);
        Self { gate, lane, started: Instant::now() }
    }

    pub(crate) fn lane(&self) -> u8 {
        self.lane
    }
}

impl Drop for WaitRegistration {
    fn drop(&mut self) {
        self.gate.waiting[self.lane as usize].store(false, Ordering::SeqCst);
        let elapsed = self.started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.gate.last_wait_ns.store(elapsed, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{Barrier, Mutex};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn disabled_gate_bypasses_without_owner_or_release() {
        let gate = LanePhaseGate::new();
        assert!(!gate.is_enabled());
        let first = gate.try_acquire(0).expect("disabled gate bypasses");
        let second = gate.try_acquire(1).expect("disabled gate bypasses");
        assert!(first.is_bypass() && second.is_bypass());
        assert!(!first.is_held());
        assert_eq!(gate.owner(), None);
        drop(first);
        drop(second);
        let stats = gate.snapshot();
        assert_eq!(stats.bypass, 2);
        assert_eq!(stats.acquired, 0);
        assert_eq!(stats.released, 0);
        assert!(gate.try_acquire(2).is_none(), "invalid lane must not acquire");
        assert_eq!(gate.owner(), None);
    }

    #[test]
    fn mutual_exclusion_release_and_fair_next_lane() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let first = gate.try_acquire(0).expect("lane 0 takes the free gate");
        assert!(!first.is_bypass() && first.is_held());
        assert_eq!(first.lane(), 0);
        assert_eq!(gate.owner(), Some(0));
        assert!(gate.try_acquire(1).is_none(), "peer excluded while lane 0 owns");
        assert!(gate.try_acquire(0).is_none(), "held permit cannot be reacquired");
        drop(first);
        assert_eq!(gate.owner(), None);
        assert_eq!(gate.next_lane(), 1);
        let second = gate.try_acquire(1).expect("peer takes the released gate");
        assert_eq!(gate.owner(), Some(1));
        drop(second);
        assert_eq!(gate.owner(), None);
        assert_eq!(gate.next_lane(), 0);
        let stats = gate.snapshot();
        assert_eq!((stats.acquired, stats.released, stats.bypass), (2, 2, 0));
        assert!(!stats.waiting[0] && !stats.waiting[1]);
    }

    #[test]
    fn waiting_registration_blocks_peer_until_next_lane_acquires() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let owner = gate.try_acquire(0).expect("lane 0 acquires");
        let wait_peer = gate.wait_registration(1);
        assert_eq!(wait_peer.lane(), 1);
        assert!(gate.waiting(1));
        assert!(gate.try_acquire(1).is_none(), "owner still holding");
        drop(owner);
        assert_eq!(gate.next_lane(), 1);
        assert!(gate.try_acquire(0).is_none(), "lane 0 yields to waiting lane 1");
        std::thread::sleep(Duration::from_micros(50));
        let peer = gate.try_acquire(1).expect("next lane acquires");
        drop(wait_peer);
        assert!(!gate.waiting(1));
        drop(peer);
        assert_eq!(gate.next_lane(), 0);
        let stats = gate.snapshot();
        assert_eq!((stats.acquired, stats.released), (2, 2));
        assert!(stats.last_wait_ns > 0, "wait registration recorded elapsed ns");
    }

    #[test]
    fn no_peer_waiting_falls_through_even_when_next_points_at_peer() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let first = gate.try_acquire(1).expect("lane 1 takes an unwaited free gate");
        drop(first);
        assert_eq!(gate.next_lane(), 0);
        assert!(!gate.waiting(0));
        // `next` points at lane 0, but lane 0 has no staged waiting wave, so
        // lane 1 must not wait for a baton nobody wants.
        let again = gate.try_acquire(1).expect("lane 1 falls through");
        assert_eq!(again.lane(), 1);
        drop(again);
        assert_eq!(gate.next_lane(), 0);
    }

    #[test]
    fn withdraw_on_drop_and_timeout_path_cannot_deadlock() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let owner = gate.try_acquire(0).expect("lane 0 acquires");
        let wait_peer = gate.wait_registration(1);
        assert!(gate.waiting(1));
        // Simulate the peer's timeout/cancel path: its wait guard is dropped
        // without acquiring the permit.
        drop(wait_peer);
        assert!(!gate.waiting(1));
        drop(owner);
        // The withdrawn peer does not hold a baton; lane 0 can proceed.
        let again = gate.try_acquire(0).expect("lane 0 reacquires after peer withdrew");
        drop(again);
        assert_eq!(gate.next_lane(), 1);
        let peer = gate.try_acquire(1).expect("peer can acquire after timeout");
        drop(peer);
        let stats = gate.snapshot();
        assert_eq!((stats.acquired, stats.released), (3, 3));
        assert!(!stats.waiting[0] && !stats.waiting[1]);
    }

    #[test]
    fn permit_drop_releases_on_panic_unwind() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let permit = gate.try_acquire(0).expect("lane 0 acquires");
        let result = catch_unwind(AssertUnwindSafe(move || {
            let _held = permit;
            panic!("simulated worker failure while holding permit");
        }));
        assert!(result.is_err());
        assert_eq!(gate.owner(), None);
        assert_eq!(gate.next_lane(), 1);
        let stats = gate.snapshot();
        assert_eq!((stats.acquired, stats.released), (1, 1));
        let peer = gate.try_acquire(1).expect("peer acquires after unwind");
        drop(peer);
    }

    #[test]
    fn disabling_bypasses_while_an_owner_is_held_and_resumes_afterward() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        let owner = gate.try_acquire(0).expect("lane 0 acquires");
        gate.set_enabled(false);
        let bypass = gate.try_acquire(1).expect("disabled gate bypasses");
        assert!(bypass.is_bypass());
        assert_eq!(gate.owner(), Some(0));
        drop(bypass);
        assert_eq!(gate.owner(), Some(0));
        gate.set_enabled(true);
        assert!(gate.try_acquire(1).is_none(), "owner still held after re-enable");
        drop(owner);
        assert_eq!(gate.next_lane(), 1);
        let peer = gate.try_acquire(1).expect("peer acquires after owner drops");
        drop(peer);
    }

    #[test]
    fn two_thread_ping_pong_is_strictly_alternating_without_overlap() {
        let gate = LanePhaseGate::new();
        gate.set_enabled(true);
        // Both wait guards are live before the first attempt, so `next`
        // (initially lane 0) enforces strict alternation even if lane 1 runs
        // its first iteration first.
        let wait0 = WaitRegistration::new(&gate, 0);
        let wait1 = WaitRegistration::new(&gate, 1);
        let barrier = Arc::new(Barrier::new(2));
        let busy = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::<u8>::with_capacity(128)));
        const ROUNDS: usize = 64;
        let mut handles = Vec::new();
        for (lane, wait) in [(0u8, wait0), (1u8, wait1)] {
            let gate = Arc::clone(&gate);
            let barrier = Arc::clone(&barrier);
            let busy = Arc::clone(&busy);
            let log = Arc::clone(&log);
            handles.push(thread::spawn(move || {
                let _wait = wait; // kept live for the whole ping-pong
                barrier.wait();
                let deadline = Instant::now() + Duration::from_secs(10);
                for _ in 0..ROUNDS {
                    let permit = loop {
                        if let Some(permit) = gate.try_acquire(lane) {
                            break permit;
                        }
                        assert!(Instant::now() < deadline, "lane {lane} timed out waiting for phase");
                        thread::yield_now();
                    };
                    assert!(!permit.is_bypass());
                    assert!(!busy.swap(true, Ordering::SeqCst), "two lanes overlapped in the gate");
                    log.lock().unwrap().push(lane);
                    thread::yield_now();
                    assert!(busy.swap(false, Ordering::SeqCst));
                    drop(permit);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("ping-pong worker panicked");
        }
        let observed = log.lock().unwrap().clone();
        assert_eq!(observed.len(), 2 * ROUNDS);
        for (index, lane) in observed.iter().enumerate() {
            assert_eq!(*lane, (index % 2) as u8, "turns must alternate 0,1,0,1: {observed:?}");
        }
        assert_eq!(gate.owner(), None);
        assert_eq!(gate.next_lane(), 0);
        let stats = gate.snapshot();
        assert_eq!(stats.acquired, 2 * ROUNDS as u64);
        assert_eq!(stats.released, 2 * ROUNDS as u64);
    }
}
