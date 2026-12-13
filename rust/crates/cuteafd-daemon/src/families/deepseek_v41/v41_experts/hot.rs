//! Coordinator hot-expert cache: a fixed offline set of routed experts stays
//! resident on the RTX at full EXL3 width. Decode waves are split in two:
//!
//! * the local EXL3 wave consumes the router's ids/routing unchanged; its
//!   compact package maps hot experts to local slots and every other id to -1,
//!   so it computes exactly the hot routes at full width;
//! * a fixed-shape route-mask kernel writes the Spark request with hot routes
//!   replaced by id -1 and a zero gate weight. The b12x route pack drops those
//!   routes, so the Sparks never read their weights, while the `(rows, top-k)`
//!   wave shape stays exactly the same (capture-safe).
//!
//! The final reduction adds the local partial as one extra BF16 plane before
//! the single final rounding. Prefill is deliberately untouched: it keeps
//! sending every route to the Sparks (and therefore reads every expert).
use super::super::v41_backbone_router::RouterOutput;
use crate::shared::experts::exl3::{
    execution::{Exl3Epilogue, Exl3Execution, Exl3InputFormat, Exl3Modules, Exl3ReductionPlan,
        Exl3RowPolicy, Exl3Workspace},
    Exl3Weights,
};
use crate::shared::memory::{DeviceAllocation, LoadStream, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader::{HotExpertSet, HotLayer, V41Exl3Manifest};
use std::{collections::BTreeMap, path::Path, rc::Rc};

/// `HOT_EXPERTS=<pack directory>`; unset or empty means off.
pub const HOT_EXPERTS_KEY: &str = "HOT_EXPERTS";

/// Pure reference of the device route split, shared by tests and diagnostics.
///
/// A route is hot when its id is a valid expert with a non-negative hot-map
/// entry. Hot routes become `id = -1`, `weight = 0`; every other route is
/// copied bit-identically (`-1` stays `-1`, out-of-range ids stay untouched).
pub fn split_routes(ids: &[i32], routing: &[f32], hot: &[i32]) -> (Vec<i32>, Vec<f32>) {
    let mut remote_ids = Vec::with_capacity(ids.len());
    let mut remote_routing = Vec::with_capacity(routing.len());
    for (&id, &weight) in ids.iter().zip(routing) {
        let is_hot = id >= 0
            && (id as usize) < hot.len()
            && hot[id as usize] >= 0;
        remote_ids.push(if is_hot { -1 } else { id });
        remote_routing.push(if is_hot { 0.0 } else { weight });
    }
    (remote_ids, remote_routing)
}

/// Device hot map: -1 for every expert the cache does not hold, 1 for a
/// resident one. `v41_route_mask` (and [`split_routes`]) treat any
/// non-negative entry as hot, so the miss sentinel must be negative.
pub fn hot_map_words(experts: usize, resident: &[usize]) -> Vec<i32> {
    let mut words = vec![-1i32; experts];
    for &expert in resident {
        if expert < experts {
            words[expert] = 1;
        }
    }
    words
}

/// One lane's hot cache: compact weights (shared by every capacity), one
/// execution per installed capacity, per-layer hot maps and the mask outputs.
pub(crate) struct HotExpertCache<'a> {
    // Drop this lane's stream before any execution, weight or buffer owner.
    stream: LoadStream<'a>,
    states: Vec<Exl3Execution<'a>>,
    reduction_plan: Exl3ReductionPlan,
    /// Hot layer id -> index in the shared weight vector.
    positions: BTreeMap<usize, usize>,
    /// Global expert count, for validating mask outputs.
    experts: usize,
    geometry: ExpertGeometry,
    capacity: u32,
    /// Per hot layer: 1 for a resident expert, -1 everywhere else.
    maps: BTreeMap<usize, DeviceAllocation<'a>>,
    remote_ids: DeviceAllocation<'a>,
    remote_routing: DeviceAllocation<'a>,
    /// Stable BF16 hot partial for captured decode graphs.
    partial: DeviceAllocation<'a>,
    mask: cuteafd_ffi::V41HotRouteMask<'a>,
    reducer: cuteafd_ffi::V41CompactReducer<'a>,
    _weights: Rc<Vec<Exl3Weights<'a>>>,
    _arena: Rc<Exl3Workspace<'a>>,
}

impl<'a> HotExpertCache<'a> {
    /// Device bytes this lane adds to the planner's RTX owner: compact weight
    /// arenas, the shared EXL3 workspace, per-capacity scratch, mask outputs,
    /// per-layer maps and the BF16 partial.
    pub fn device_bytes(
        directory: &Path,
        manifest: &V41Exl3Manifest,
        set: &HotExpertSet,
        capacity: u32,
    ) -> Result<usize> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let weights = set.arena_bytes(manifest)?;
        let workspace = super::local::LocalExpertWave::exl3_device_bytes(directory, capacity)?;
        let hidden = geometry.hidden as usize;
        let topk = geometry.topk as usize;
        let lanes = capacity as usize * (hidden * 2 + 2 * topk * 4);
        let maps = set.layers_selected.len()
            .checked_mul(geometry.experts as usize * 4)
            .context("hot map bytes overflow")?;
        weights.checked_add(workspace).and_then(|bytes| bytes.checked_add(lanes))
            .and_then(|bytes| bytes.checked_add(maps))
            .context("hot cache device bytes overflow")
    }

    /// Load the compact weight arenas shared by every decode lane.
    ///
    /// # Safety
    /// `manifest` is the installed checkpoint and the caller admits
    /// `set.arena_bytes(manifest)` plus load staging on this device.
    pub unsafe fn load_weights(
        library: &'a NativeLibrary,
        manifest: &V41Exl3Manifest,
        set: &HotExpertSet,
    ) -> Result<Rc<Vec<Exl3Weights<'a>>>> {
        set.validate(manifest)?;
        ensure!(!set.layers_selected.is_empty(), "hot cache has no selected layer");
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        ensure!(manifest.experts.experts == set.experts && manifest.experts.hidden == geometry.hidden as usize
            && manifest.experts.intermediate == geometry.intermediate as usize,
            "hot pack geometry differs from the installed EXL3 package");
        let mut weights = Vec::with_capacity(set.layers_selected.len());
        for layer in &set.layers_selected {
            weights.push(Exl3Weights::load_hot(library, manifest, layer, usize::MAX)?);
        }
        Ok(Rc::new(weights))
    }

    /// Bind one decode lane's capacities around the shared compact weights.
    ///
    /// # Safety
    /// `directory` holds trusted SM120 EXL3 exports for `capacity`, and the
    /// admitted lane budget covers [`Self::device_bytes`] minus the weights.
    pub unsafe fn new(
        library: &'a NativeLibrary,
        manifest: &V41Exl3Manifest,
        set: &HotExpertSet,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        directory: &Path,
        capacity: u32,
        budget: usize,
        modules: Vec<Exl3Modules<'a>>,
    ) -> Result<Self> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let needed = Self::device_bytes(directory, manifest, set, capacity)?;
        ensure!(needed <= budget, "hot cache needs {needed} device bytes, budget is {budget}");
        ensure!(cuteafd_core::V41_TARGET_CAPACITIES.contains(&u64::from(capacity)),
            "invalid hot cache capacity");
        ensure!(weights.len() == set.layers_selected.len(), "hot weight/layer count differs");
        let positions = set.layers_selected.iter().enumerate()
            .map(|(index, layer)| (layer.layer, index))
            .collect::<BTreeMap<_, _>>();
        let capacities = Exl3RowPolicy::for_geometry(geometry).capacities(capacity as usize)?
            .into_iter().map(|c| c as u32).collect::<Vec<_>>();
        let directories: Vec<_> = capacities.iter().map(|c| directory.join(format!("m{c}"))).collect();
        let reduction_plan = Exl3ReductionPlan::new(&directories)?;
        let arena = Exl3Workspace::new(library, &directories, Exl3Epilogue::Sum)?;
        ensure!(modules.len() == capacities.len(), "hot cache capacity/module count differs");
        let mut states = Vec::with_capacity(capacities.len());
        for (capacity, modules) in capacities.iter().copied().zip(modules) {
            // SAFETY: every state shares this lone lane's arena and stream.
            let state = unsafe {
                Exl3Execution::with_modules(library, weights.clone(), modules, Exl3Epilogue::Sum,
                    Some(arena.clone()))?
            };
            ensure!(state.capacity() == capacity as usize && state.output_element_bytes() == 4,
                "hot cache requires matching capacity and FP32 output");
            states.push(state);
        }
        let stream = LoadStream { library, raw: library.cuda_stream_create()? };
        let mut maps = BTreeMap::new();
        for layer in &set.layers_selected {
            let words = hot_map_words(geometry.experts as usize, &layer.experts);
            let mut host = vec![0u8; words.len() * 4];
            for (dst, word) in host.chunks_exact_mut(4).zip(words) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            let allocation = DeviceAllocation::new(library, host.len(), Tag::weights("experts/hot-map"))?;
            library.copy_h2d(allocation.buffer, &host)?;
            maps.insert(layer.layer, allocation);
        }
        let routes = capacity as usize * geometry.topk as usize;
        let hidden = geometry.hidden as usize;
        Ok(Self {
            stream,
            states,
            reduction_plan,
            positions,
            experts: geometry.experts as usize,
            geometry,
            capacity,
            maps,
            remote_ids: DeviceAllocation::new(library, routes * 4, Tag::workspace("experts/hot-ids"))?,
            remote_routing: DeviceAllocation::new(library, routes * 4, Tag::workspace("experts/hot-routing"))?,
            partial: DeviceAllocation::new(library, capacity as usize * hidden * 2, Tag::workspace("experts/hot-partial"))?,
            mask: library.v41_hot_route_mask()?,
            reducer: library.v41_compact_reducer()?,
            _weights: weights,
            _arena: arena,
        })
    }

    /// Whether this layer has a resident hot set.
    pub fn contains(&self, layer: usize) -> bool {
        self.positions.contains_key(&layer)
    }

    /// Masked remote ids/routing for one decode wave (graph-safe, fixed shape).
    ///
    /// # Safety
    /// The router outputs are complete on `stream`'s device and stay live
    /// through this launch; `rows <= capacity`.
    pub unsafe fn mask_remote(
        &self,
        layer: usize,
        rows: u32,
        ids: CuteafdDeviceBuffer,
        routing: CuteafdDeviceBuffer,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<[CuteafdDeviceBuffer; 2]>> {
        let Some(map) = self.maps.get(&layer) else { return Ok(None) };
        let routes = rows as usize * self.geometry.topk as usize;
        ensure!(rows > 0 && rows <= self.capacity && ids.bytes >= routes * 4
            && routing.bytes >= routes * 4,
            "hot route mask input extent differs");
        let mut out_ids = self.remote_ids.buffer;
        out_ids.bytes = routes * 4;
        let mut out_routing = self.remote_routing.buffer;
        out_routing.bytes = routes * 4;
        // SAFETY: checked extents, disjoint lane-owned outputs, and the
        // router's producer is ordered on `stream` by the caller.
        unsafe {
            self.mask.launch(ids.ptr.cast(), routing.ptr.cast(), map.buffer.ptr.cast(),
                out_ids.ptr.cast(), out_routing.ptr.cast(), routes as u32,
                self.experts as u32, stream)?
        };
        Ok(Some([out_ids, out_routing]))
    }

    /// Run the hot routes of one decode wave and return the BF16 token partial
    /// (one extra reduction plane without the shared expert).
    ///
    /// # Safety
    /// Router outputs are complete on `stream`'s device and stay immutable;
    /// the return buffer lives in this lane and must not be used concurrently.
    pub unsafe fn execute(
        &mut self,
        layer: usize,
        routed: &RouterOutput<'_>,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<CuteafdDeviceBuffer>> {
        let Some(&position) = self.positions.get(&layer) else { return Ok(None) };
        let rows = routed.rows;
        let routes = rows as usize * self.geometry.topk as usize;
        ensure!(rows > 0 && rows <= self.capacity
            && routed.ids.bytes >= routes * 4 && routed.routing.bytes >= routes * 4
            && routed.expert_input.bytes >= rows as usize * (self.geometry.hidden as usize
                + self.geometry.hidden as usize / 32),
            "hot local route input extent differs");
        let index = self.reduction_plan.execution_index(rows as usize, rows as usize,
            self.states.iter().map(|state| state.capacity()))?;
        let state = &mut self.states[index];
        // SAFETY: the caller retains the router outputs and this lane's stream
        // order through the compacting copy below.
        let tokens = unsafe {
            state.launch_layer(position, [routed.expert_input, routed.ids, routed.routing],
                rows as usize, stream)?
        };
        let mut partial = self.partial.buffer;
        partial.bytes = rows as usize * self.geometry.hidden as usize * 2;
        // SAFETY: one FP32 token plane in, one disjoint BF16 plane out.
        unsafe {
            self.reducer.compact_tokens(tokens.ptr.cast(), partial.ptr.cast(), rows, stream)?;
        }
        Ok(Some(partial))
    }

}

/// One configured pack for the process, or `None` when `HOT_EXPERTS` is unset.
pub fn configured() -> Result<Option<&'static HotExpertSet>> {
    cuteafd_loader::v41_hot_experts::configured()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_masks_only_hot_routes_and_preserves_every_other_bit() {
        let hot = [0, -1, 1, -1, 1];
        let ids = [0, 1, 2, 3, -1, 5, 0];
        let routing = [0.5f32, f32::NAN, 1.0, 0.0, -2.5, f32::INFINITY, -0.0];
        let (remote_ids, remote_routing) = split_routes(&ids, &routing, &hot);
        // hot = [0, -1, 1, -1, 1]: ids 0, 2, 4 and 0 are resident.
        assert_eq!(remote_ids, vec![-1, 1, -1, 3, -1, 5, -1]);
        // Hot routes get an exact zero weight; everything else keeps its bits.
        for route in [0usize, 2, 4, 6] {
            assert_eq!(remote_routing[route].to_bits(), 0.0f32.to_bits(), "route {route}");
        }
        assert!(remote_routing[1].is_nan());
        assert_eq!(remote_routing[3].to_bits(), 0.0f32.to_bits());
        assert_eq!(remote_routing[5].to_bits(), f32::INFINITY.to_bits());
    }

    #[test]
    fn device_map_marks_only_resident_experts_hot() {
        let words = hot_map_words(8, &[1, 5, 99]);
        assert_eq!(words, vec![-1, 1, -1, -1, -1, 1, -1, -1]);
        // The device map and the pure route split agree on every id.
        let ids = (0..8).chain([-1, 8, 99]).collect::<Vec<i32>>();
        let (masked, _) = split_routes(&ids, &vec![1.0; ids.len()], &words);
        // words[0] and words[2..4] are misses; 1 and 5 are resident.
        assert_eq!(masked, vec![0, -1, 2, 3, 4, -1, 6, 7, -1, 8, 99]);
    }

    #[test]
    fn out_of_range_ids_are_copied_and_the_split_is_length_preserving() {
        let hot = [-1i32; 8];
        let ids = [8, 9, -2, 7, -1];
        let routing = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let (remote_ids, remote_routing) = split_routes(&ids, &routing, &hot);
        assert_eq!(remote_ids, ids);
        assert_eq!(remote_routing, routing);
        assert_eq!(remote_ids.len(), ids.len());
        // A hot map shorter than the ids also leaves them untouched.
        let (short_ids, _) = split_routes(&[100, 101], &[1.0, 1.0], &hot);
        assert_eq!(short_ids, [100, 101]);
    }
}
