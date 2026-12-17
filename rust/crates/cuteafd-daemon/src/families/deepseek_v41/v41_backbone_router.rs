//! Official backbone routing with block-bound inputs and canonical TP4 requests.
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_block::FfnInput;
use crate::shared::decode_graph::{CacheAttached, LayerGraphs};
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, HostAllocation, LoadStream};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41BatchRoute, V41ExpertInputQuantizer, V41ExpertTopp, V41Router,
};
use cuteafd_loader::OfficialV41Catalog;
use std::marker::PhantomData;
use std::rc::Rc;
use crate::shared::memory::row_window::RowWindow;
#[cfg(test)]
thread_local! {
    static PRIVATE_ALIAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
const ROW_BYTES: [usize; 6] = [10240, 1, 1536, 24, 24, 5280];
/// The routed scaling factor the V4.1 router kernels write (`1.5`).
const ROUTED_SCALE: f32 = 1.5;
/// `CUTEAFD_DIAG_V41_BATCH_ROUTE=keep,pool,min_rows` turns on batch-aware expert
/// re-routing (OEA-style) for decode waves: lossy, off by default. `keep` is
/// the number of a row's own top picks that never move (1..5), `pool` the
/// depth of its ranked candidate list for the remaining slots (6..12), and
/// `min_rows` the smallest wave that re-routes (>= 2). pico-dgx-ds4 serves
/// `4,12,9`. pico: `DSGB10_OEA`.
pub(crate) const BATCH_ROUTE_ENV: &str = "CUTEAFD_DIAG_V41_BATCH_ROUTE";

/// The batch-aware re-routing rule and the wave width that arms it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchRoute {
    pub keep: usize,
    pub pool: usize,
    pub min_rows: u32,
}
impl BatchRoute {
    /// `None` when the key is unset, empty, `off` or `0`; an invalid value is
    /// an error (never a silent fallback to the untuned default).
    pub(crate) fn parse(raw: &str) -> Result<Option<Self>> {
        let raw = raw.trim();
        if raw.is_empty() || raw == "off" || raw == "0" {
            return Ok(None);
        }
        let mut fields = raw.split(',');
        let (Some(keep), Some(pool), Some(min_rows), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            anyhow::bail!(
                "{BATCH_ROUTE_ENV}={raw:?} must be keep,pool,min_rows (e.g. 4,12,9) or unset"
            );
        };
        let parse = |field: &str, name: &str| -> Result<u32> {
            field.trim().parse().with_context(|| {
                format!("{BATCH_ROUTE_ENV}={raw:?}: {name} must be a non-negative integer")
            })
        };
        let (keep, pool, min_rows) = (
            parse(keep, "keep")?,
            parse(pool, "pool")?,
            parse(min_rows, "min_rows")?,
        );
        ensure!(
            (1..6).contains(&keep) && (6..=12).contains(&pool) && min_rows >= 2,
            "{BATCH_ROUTE_ENV}={raw:?} needs 1 <= keep < 6, 6 <= pool <= 12 and min_rows >= 2"
        );
        Ok(Some(Self {
            keep: keep as usize,
            pool: pool as usize,
            min_rows,
        }))
    }
    fn from_env() -> Result<Option<Self>> {
        match std::env::var(BATCH_ROUTE_ENV) {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                anyhow::bail!("{BATCH_ROUTE_ENV} is not valid unicode")
            }
        }
    }
}

/// `EXPERT_TOPP` (DeepSeek V4.1 only; default `0.85`, Mia's recipe): row-local
/// routed-expert top-p pruning for decode and verify rows, matching TensorFold's
/// backbone `prune_row` (`min_w=0`, `min_k=3`, renormalise to the routed scaling
/// factor). Lossy: each row ranks its six weights by fraction (lower slot first
/// on ties), keeps every slot whose rank is below three or whose predecessor
/// fraction sum is below `p`, and masks the rest as id `UINT32_MAX`, weight 0
/// (the Spark reads no weights for a masked route). `off` or `1` restores exact
/// routing. The rule reads only the row's own weights, so a verify row prunes
/// exactly as it would decoded alone; prefill rows and local (5090) layers are
/// never pruned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpertTopp {
    pub p: f32,
}

/// Launch-key parser for `EXPERT_TOPP`: `off` or `1` selects exact routing,
/// `0 < p < 1` selects the rule; anything else is an error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpertToppSetting(pub Option<ExpertTopp>);
impl ExpertToppSetting {
    pub(crate) const DEFAULT: &'static str = "0.85";
    pub(crate) fn parse(raw: &str) -> Result<Self> {
        let raw = raw.trim();
        if raw == "off" {
            return Ok(Self(None));
        }
        let p: f32 = raw.parse().map_err(|_| anyhow::anyhow!(
            "EXPERT_TOPP must be off, 1, or a number 0 < p < 1 (e.g. 0.85), got {raw:?}"))?;
        if p == 1.0 {
            return Ok(Self(None));
        }
        ensure!(p > 0.0 && p < 1.0,
            "EXPERT_TOPP must be off, 1, or a number 0 < p < 1 (e.g. 0.85), got {raw:?}");
        Ok(Self(Some(ExpertTopp { p })))
    }
    pub(crate) fn rule(self) -> Option<ExpertTopp> { self.0 }
}
impl std::str::FromStr for ExpertToppSetting {
    type Err = String;
    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(raw).map_err(|error| error.to_string())
    }
}
/// Whether a launch prunes: a decode/verify pass on a full-request router (a
/// prefill row must keep complete distinct routes).
fn expert_topp_required(phase: Option<cuteafd_ffi::expert_usage::UsagePhase>, full_request: bool) -> bool {
    phase == Some(cuteafd_ffi::expert_usage::UsagePhase::Decode) && full_request
}

/// Whether a launch re-routes, as a pure function of the armed rule, the pass
/// phase, the layer's placement, the wave width and the wave descriptor (the
/// router method reads those from its own state). `None` keeps the router's
/// own selection bit-exactly.
pub(crate) fn batch_route_gate(
    rule: Option<BatchRoute>,
    phase: Option<cuteafd_ffi::expert_usage::UsagePhase>,
    full_request: bool,
    rows: u32,
    wave: Option<WaveRows>,
) -> Option<BatchRoute> {
    let rule = rule?;
    if !batch_route_required(rule, phase, full_request, rows) {
        return None;
    }
    let wave = wave?;
    if wave.padded { return None; }
    (wave.rows == rows && wave.requests >= 2).then_some(rule)
}

/// The gate's preconditions before the wave descriptor: an armed rule, a
/// decode pass, a remote layer and a wide enough wave. A launch that satisfies
/// these must carry its descriptor; one that does not never re-routes.
fn batch_route_required(
    rule: BatchRoute,
    phase: Option<cuteafd_ffi::expert_usage::UsagePhase>,
    full_request: bool,
    rows: u32,
) -> bool {
    phase == Some(cuteafd_ffi::expert_usage::UsagePhase::Decode)
        && full_request
        && rows >= rule.min_rows
}

/// One launch's routed rows: their count and how many requests they belong to.
/// A wave is one request's rows only when `requests == 1`, which never
/// re-routes (single-request and prefill waves stay bit-exact).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WaveRows {
    pub rows: u32,
    pub requests: u32,
    /// A wave carrying any padded row never batch re-routes: padded rows are
    /// excluded from the descriptor counts and the gate below rejects it.
    pub padded: bool,
}
impl WaveRows {
    pub(crate) fn of(rows: &[ExpertRow]) -> Result<Self> {
        use cuteafd_transport::ExpertV2SourceKind;
        ensure!(
            !rows.is_empty() && rows.len() <= 4096,
            "invalid batch-route wave width"
        );
        // Prefill is the only kind that never re-routes: it is the phase the
        // caller gates on, and its rows must never join a decode wave's core.
        ensure!(
            rows.iter().all(|row| row.kind != ExpertV2SourceKind::Prefill),
            "batch-route wave carries prefill rows"
        );
        let real: Vec<&ExpertRow> = rows.iter().filter(|row| !row.padded).collect();
        let mut requests: Vec<u64> = real.iter().map(|row| row.request_id).collect();
        requests.sort_unstable();
        requests.dedup();
        Ok(Self {
            rows: real.len() as u32,
            requests: requests.len() as u32,
            padded: rows.iter().any(|row| row.padded),
        })
    }
}

unsafe fn record_v41_routes(usage: Option<&cuteafd_ffi::expert_usage::ExpertUsage<'_>>,
    device: i32, layer: usize, ids: *const std::ffi::c_void, rows: usize,
    phase: cuteafd_ffi::expert_usage::UsagePhase, stream: *mut std::ffi::c_void) -> Result<()> {
    let Some(usage) = usage else { return Ok(()); };
    let tally = usage.routes(device, layer, phase)?;
    // Count the live rows in one launch outside the router's phase-less graph.
    // SAFETY: the caller retains rows * 6 ids on the router's producer stream.
    unsafe { tally.record(ids, rows, None, 511, true, stream) }
}

/// Reserve planes: hidden, mask, scores, ids, routing, wire. These outputs
/// may survive hooks or be read on fork streams. Pinned staging and the ring
/// remain per-slot: host reads its [40][unit][6] ring only after its stream
/// drains, so another slot's queued D2H can never write the read allocation.
pub(crate) struct BackboneRouterStorage<'a> {
    stream: LoadStream<'a>,
    buffers: Vec<DeviceAllocation<'a>>,
    rows: u32,
    unit: u32,
}
impl<'a> BackboneRouterStorage<'a> {
    pub(crate) fn storage_bytes(rows: u32, unit: u32) -> Result<usize> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS,
            "invalid router storage rows/unit");
        Ok(Self::allocation_sizes(rows).into_iter().sum())
    }
    fn allocation_sizes(rows: u32) -> [usize; 6] { ROW_BYTES.map(|n| n * rows as usize) }
    pub(crate) fn new(library: &'a NativeLibrary, rows: u32, unit: u32) -> Result<Rc<Self>> {
        Self::storage_bytes(rows, unit)?;
        Ok(Rc::new(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            buffers: Self::allocation_sizes(rows).into_iter()
                .map(|n| DeviceAllocation::new(library, n, Tag::workspace("v41/backbone-router"))).collect::<Result<_>>()?,
            rows, unit,
        }))
    }
}
impl Drop for BackboneRouterStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: this storage owns its stream; drain before freeing planes.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }, "router storage");
    }
}

pub(crate) struct BackboneRouterWeights<'a> {
    library: &'a NativeLibrary,
    layer: usize,
    tensors: NativeRtxTensors<'a>,
    nvfp4: bool,
    expert_topp: Option<ExpertTopp>,
}

pub(crate) fn request_hidden_format(nvfp4: bool) -> (cuteafd_transport::ExpertV2Dtype, usize) {
    if nvfp4 {
        (cuteafd_transport::ExpertV2Dtype::Bf16, 10240)
    } else {
        (cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280)
    }
}
impl<'a> BackboneRouterWeights<'a> {
    pub(crate) fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)
    }
    pub(super) fn names(layer: usize) -> Result<Vec<String>> {
        ensure!(layer < 40, "invalid backbone router layer");
        Ok(["weight", "bias", "bias_vl"]
            .map(|n| format!("layers.{layer}.ffn.gate.{n}"))
            .to_vec())
    }
    pub fn device_bytes(catalog: &OfficialV41Catalog, layer: usize) -> Result<usize> {
        let bytes = NativeRtxTensors::plan(catalog, &Self::names(layer)?)?;
        ensure!(
            bytes == 3_935_232,
            "unexpected backbone router weight geometry"
        );
        Ok(bytes)
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
        budget: usize,
        staging: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, layer, budget, staging, None, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, layer: usize,
        budget: usize, staging: usize, arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
        expert_topp: Option<ExpertTopp>) -> Result<Self> {
        ensure!(
            Self::device_bytes(catalog, layer)? <= budget,
            "backbone router weights exceed budget"
        );
        Ok(Self {
            library,
            layer,
            nvfp4: catalog.nvfp4().is_some(),
            expert_topp,
            tensors: NativeRtxTensors::load_in(
                library, catalog, &Self::names(layer)?, budget, staging, arena,
            )?,
        })
    }

    /// The buffers a decode step reads (L2 prefetch): gate weight and biases.
    pub(crate) fn decode_reads(&self) -> Vec<CuteafdDeviceBuffer> {
        Self::names(self.layer).into_iter().flatten().filter_map(|name| self.tensors.get(&name).ok()).collect()
    }
    pub fn wave(&self, capacity: u32, budget: usize) -> Result<BackboneRouterWave<'_, 'a>> {
        ensure!(
            BackboneRouterWave::device_bytes(capacity)? <= budget,
            "backbone router wave exceeds budget"
        );
        self.on_storage(BackboneRouterStorage::new(self.library, capacity, capacity)?)
    }
    pub(crate) fn on_storage(&self, storage: Rc<BackboneRouterStorage<'a>>) -> Result<BackboneRouterWave<'_, 'a>> {
        ensure!(std::ptr::eq(storage.stream.library, self.library)
            && storage.buffers[0].buffer.device_id == self.library.cuda_get_device()?, "router storage device/library differs");
        let capacity = storage.unit;
        let expert_topp = self.expert_topp;
        let expert_topp_kernel = match expert_topp {
            Some(_) => Some(self.library.v41_expert_topp()?),
            None => None,
        };
        let batch_route = BatchRoute::from_env()?;
        let batch_route_kernel = match batch_route {
            Some(rule) => {
                tracing::info!(keep = rule.keep, pool = rule.pool, min_rows = rule.min_rows,
                    "V4.1 batch-aware expert re-routing armed (opt-in, lossy: decode waves of \
                     >= 2 requests only)");
                Some(self.library.v41_batch_route()?)
            }
            None => None,
        };
        Ok(BackboneRouterWave {
            #[cfg(test)]
            private_stream: if PRIVATE_ALIAS.with(|flag| flag.get()) {
                Some(LoadStream { library: self.library, raw: self.library.cuda_stream_create()? })
            } else { None },
            storage,
            expert_usage: None,
            window: RowWindow::NONE,
            kernel: self.library.v41_router()?,
            input_quantizer: self.library.v41_expert_input_quantizer()?,
            // Explicit route diagnostics and the non-deferred mask upload only;
            // ordinary router execution never downloads route ids.
            request_staging: HostAllocation::new(self.library, capacity as usize * 24, Tag::staging("v41/backbone-router"))?,
            mask_staging: HostAllocation::new(self.library, capacity as usize, Tag::staging("v41/backbone-router"))?,
            route_ring: Some(HostAllocation::new(self.library, 40 * capacity as usize * 24, Tag::staging("v41/backbone-router"))?),
            ring_capture: false,
            ring_pending: Vec::with_capacity(40),
            weights: self,
            tokens: Vec::new(),
            layer: self.layer,
            capacity,
            graphs: LayerGraphs::new(self.library, super::graph_policy::max_decode_rows(), "deepseek_v41"),
            other_graphs: LayerGraphs::new(self.library, super::graph_policy::max_decode_rows(), "deepseek_v41"),
            full_request: true,
            batch_route,
            batch_route_kernel,
            expert_topp,
            expert_topp_kernel,
            wave_rows: None,
            ready: None,
            origin: None,
            wait: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(self.library)),
        })
    }
}
pub(crate) struct RouterOutput<'a> {
    pub layer: usize,
    pub rows: u32,
    pub input: CuteafdDeviceBuffer,
    pub expert_input: CuteafdDeviceBuffer,
    request_nvfp4: bool,
    pub mask: CuteafdDeviceBuffer,
    pub scores: CuteafdDeviceBuffer,
    pub ids: CuteafdDeviceBuffer,
    pub routing: CuteafdDeviceBuffer,
    pub tokens: &'a [u64],
    request_staging: cuteafd_ffi::CuteafdHostBuffer,
    full_request: bool,
    origin: Option<QueryBinding>,
    /// The router's stream, on which these outputs complete (a remote layer's
    /// wave stages from it).
    pub stream: *mut std::ffi::c_void,
    _owner: PhantomData<&'a ()>,
}
impl RouterOutput<'_> {
    /// # Safety
    /// The router output and its producer stream stay live and unchanged through
    /// this copy; this diagnostic may block until queued router work completes.
    pub unsafe fn capture_route_ids(&self, library: &NativeLibrary, output: &mut Vec<[u32; 6]>) -> Result<()> {
        ensure!(self.rows > 0 && self.rows <= 4096 && self.ids.bytes == self.rows as usize * 24,
            "invalid route capture extent");
        output.resize(self.rows as usize, [0; 6]);
        // Arrays have contiguous u32 layout; every bit pattern is valid. The
        // vector is exclusively borrowed and fully initialized before copying.
        let bytes = unsafe { std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u8>(), self.ids.bytes) };
        ensure!(bytes.len() <= self.request_staging.bytes, "route capture staging extent differs");
        // Keep this diagnostic outside the graph, ordered after the producer.
        // SAFETY: the owner retains ids and pinned staging through the drain,
        // including a failed enqueue, before either buffer is read or reused.
        let copied = unsafe { library.copy_d2h_host_buffer_async(
            self.request_staging, self.ids, bytes.len(), self.stream) };
        let drained = unsafe { library.cuda_stream_synchronize(self.stream) };
        copied.and(drained)?;
        // SAFETY: the producer and diagnostic copy have completed into this staging.
        unsafe { std::ptr::copy_nonoverlapping(self.request_staging.ptr.cast::<u8>(), bytes.as_mut_ptr(), bytes.len()); }
        Ok(())
    }
    pub fn binding(&self) -> Result<QueryBinding> {
        self.origin
            .context("backbone router output has no block origin")
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    use cuteafd_loader::read_official_v41_catalog;

    #[test]
    fn expert_request_wire_format_tracks_nvfp4_checkpoint() {
        use cuteafd_transport::ExpertV2Dtype;
        assert_eq!(request_hidden_format(false), (ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280));
        assert_eq!(request_hidden_format(true), (ExpertV2Dtype::Bf16, 10240));
        for nvfp4 in [false, true] {
            for rows in [1usize, 16, 80, 4096] {
                let (_, width) = request_hidden_format(nvfp4);
                let hidden = rows * width;
                let ids = rows * 24;
                let arena = vec![0xa5u8; rows * (width + 48)];
                let (h, routes) = arena.split_at(hidden);
                let (i, w) = routes.split_at(ids);
                assert_eq!((h.len(), i.len(), w.len()), (rows * width, rows * 24, rows * 24));
            }
        }
    }
    fn bytes(library: &NativeLibrary, buffer: CuteafdDeviceBuffer) -> Result<Vec<u8>> {
        let mut result = vec![0; buffer.bytes];
        library.copy_d2h_quiescent(&mut result, buffer)?;
        Ok(result)
    }
    #[test]
    fn local_router_graphs_preserve_ids_without_remote_payload() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_ROUTER_REUSE_LIBRARY") else {
            eprintln!("skip local router GPU test: CUTEAFD_ROUTER_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_ROUTER_REUSE_MODEL").context("CUTEAFD_ROUTER_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog = read_official_v41_catalog(std::path::Path::new(&model))?;
        let weights = (0..2).map(|layer| BackboneRouterWeights::load(&library, &catalog, layer, 1 << 30, 16 << 20))
            .collect::<Result<Vec<_>>>()?;
        for rows in [1, 16, 80, 256] {
            let mut lane = weights[0].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
            lane.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            let mut handles = std::collections::HashMap::new();
            for (cycle, local) in [false, true, false, true].into_iter().enumerate() {
                for layer in 0..2 {
                    lane.rebind(&weights[layer])?;
                    lane.set_local_mode(local)?;
                    let hidden: Vec<u8> = (0..rows as usize * 5120).flat_map(|i| {
                        let x = ((i + cycle * 3 + layer) % 17) as f32 / 32.;
                        ((x.to_bits() >> 16) as u16).to_ne_bytes()
                    }).collect();
                    let mask: Vec<u8> = (0..rows).map(|i| (i % 2) as u8).collect();
                    let [input, modality] = lane.inputs();
                    library.copy_h2d(input, &hidden)?;
                    library.copy_h2d(modality, &mask)?;
                    let mut fresh = weights[layer].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
                    let [fresh_input, fresh_mask] = fresh.inputs();
                    library.copy_h2d(fresh_input, &hidden)?;
                    library.copy_h2d(fresh_mask, &mask)?;
                    // Neither eager execution nor replay may download routes.
                    unsafe { std::ptr::write_bytes(lane.request_staging.buffer.ptr, 0xa5, lane.request_staging.buffer.bytes); }
                    let actual = unsafe { lane.execute_captured(rows)? };
                    let reference = unsafe { fresh.execute(rows)? };
                    let staging = unsafe { std::slice::from_raw_parts(actual.request_staging.ptr.cast::<u8>(), actual.request_staging.bytes) };
                    assert!(staging.iter().all(|&b| b == 0xa5));
                    for (a,b) in [(actual.ids,reference.ids),(actual.routing,reference.routing),
                                  (actual.expert_input,reference.expert_input)] {
                        assert_eq!(bytes(&library,a)?,bytes(&library,b)?);
                    }
                    let mut ids = vec![[u32::MAX;6]; rows as usize + 5];
                    unsafe { actual.capture_route_ids(&library, &mut ids)?; }
                    assert_eq!(ids.len(),rows as usize);
                    let captured: Vec<u8> = ids.iter().flatten().flat_map(|v| v.to_ne_bytes()).collect();
                    assert_eq!(captured,bytes(&library,reference.ids)?);
                    assert_eq!(unsafe { actual.download_request(&library) }.is_err(),local);
                    // Two-node router/quantizer graphs may remain eager under
                    // the shared tiny-graph policy; retained handles stay stable.
                    let handle = lane.graphs.get(layer,&weights[layer]).map(|entry| entry.0);
                    if let Some(previous) = handles.insert((local,layer),handle) { assert_eq!(previous,handle); }
                    if let (Some(handle), Some(Some(other))) = (handle, handles.get(&(!local,layer))) {
                        assert_ne!(*other,handle);
                    }
                }
            }
        }
        eprintln!("PASS 32 local/remote router graph transitions with exact IDs, routes and FP8 input");
        Ok(())
    }

    #[test]
    fn real_router_rebinding_matches_fresh_owners() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_ROUTER_REUSE_LIBRARY") else {
            eprintln!("skip router reuse GPU test: CUTEAFD_ROUTER_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_ROUTER_REUSE_MODEL")
            .context("CUTEAFD_ROUTER_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog =
            read_official_v41_catalog(std::path::Path::new(&model))?;
        let weights = (0..40)
            .map(|layer| {
                BackboneRouterWeights::load(&library, &catalog, layer, 3_935_232, 1024 * 1024)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut comparisons = 0;
        for rows in [1u32, 6, 16, 80, 81, 4096] {
            let layers: Vec<usize> = if rows > 80 {
                vec![0, 20, 39]
            } else {
                (0..40).collect()
            };
            let mut lane = weights[0].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
            lane.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            let pointers = lane.inputs().map(|b| b.ptr);
            let mut handles = std::collections::HashMap::new();
            for cycle in 0..2usize {
                for &layer in &layers {
                    lane.rebind(&weights[layer])?;
                    assert!(lane.output().is_err());
                    assert_eq!(lane.inputs().map(|b| b.ptr), pointers);
                    let hidden: Vec<u8> = (0..rows as usize * 5120)
                        .flat_map(|i| {
                            let value =
                                (((i * 7 + cycle * 19 + layer * 3) % 31) as i32 - 15) as f32 / 128.;
                            ((value.to_bits() >> 16) as u16).to_ne_bytes()
                        })
                        .collect();
                    let mask: Vec<u8> = (0..rows as usize)
                        .map(|i| ((i + cycle + layer) % 2) as u8)
                        .collect();
                    let [input, modality] = lane.inputs();
                    library.copy_h2d(input, &hidden)?;
                    library.copy_h2d(modality, &mask)?;
                    let mut fresh =
                        weights[layer].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
                    let [fresh_input, fresh_mask] = fresh.inputs();
                    library.copy_d2d(fresh_input, input, input.bytes)?;
                    library.copy_d2d(fresh_mask, modality, modality.bytes)?;
                    // Poison both GPU inputs and the shared host arena before
                    // staging from an independent completed device input.
                    library.copy_h2d(input, &vec![0xff; input.bytes])?;
                    library.copy_h2d(modality, &vec![0xff; modality.bytes])?;
                    unsafe {
                        std::ptr::write_bytes(
                            lane.request_staging.buffer.ptr,
                            0xa5,
                            lane.request_staging.buffer.bytes,
                        );
                        lane.stage_inputs(fresh_input, &mask)?;
                    }
                    let actual = unsafe { lane.execute_captured(rows)? };
                    let reference = unsafe { fresh.execute(rows)? };
                    assert_eq!(actual.layer, layer);
                    for (a, b) in [
                        (actual.scores, reference.scores),
                        (actual.ids, reference.ids),
                        (actual.routing, reference.routing),
                        (actual.expert_input, reference.expert_input),
                    ] {
                        assert_eq!(bytes(&library, a)?, bytes(&library, b)?);
                    }
                    let (hidden, ids, routing) = unsafe { actual.download_request(&library)? };
                    assert_eq!(hidden, bytes(&library,
                        if reference.request_nvfp4 { reference.input } else { reference.expert_input })?);
                    assert_eq!(ids, bytes(&library, reference.ids)?);
                    assert_eq!(routing, bytes(&library, reference.routing)?);
                    for buffer in [actual.scores, actual.routing] {
                        assert!(bytes(&library, buffer)?
                            .chunks_exact(4)
                            .all(|b| f32::from_ne_bytes(b.try_into().unwrap()).is_finite()));
                    }
                    let handle = lane.graphs.get(layer, &weights[layer]).map(|entry| entry.0);
                    if cycle == 0 {
                        handles.insert(layer, handle);
                    } else {
                        assert_eq!(handles[&layer], handle);
                    }
                    comparisons += 1;
                }
                eprintln!("PASS real router rows={rows} cycle={cycle} layers={} scores/ids/routing/encoded-input exact; stable inputs and cached handles",layers.len());
            }
            assert!(unsafe { lane.execute_captured(0) }.is_err());
            assert!(lane.output().is_err());
            lane.rebind(&weights[0])?;
            unsafe {
                lane.execute_captured(rows)?;
            }
            lane.clear_graph()?;
            assert!(lane.output().is_err());
        }
        assert_eq!(comparisons, 332);
        eprintln!("PASS 332 real-weight router comparisons and invalid-row recovery");
        Ok(())
    }
}
pub(crate) struct BackboneRouterWave<'w, 'a> {
    expert_usage: Option<Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>,
    storage: Rc<BackboneRouterStorage<'a>>,
    #[cfg(test)]
    private_stream: Option<LoadStream<'a>>,
    window: RowWindow,
    kernel: V41Router<'a>,
    input_quantizer: V41ExpertInputQuantizer<'a>,
    weights: &'w BackboneRouterWeights<'a>,
    request_staging: HostAllocation<'a>,
    /// The modality mask's own pinned source under device-ordered passes, where
    /// the host stages the next layer while this layer's route download into
    /// the request arena may still be queued.
    mask_staging: HostAllocation<'a>,
    /// Device-ordered passes: each local layer's route ids, downloaded into
    /// its own slot (`[40][capacity][6]` u32) and read after the pass drains.
    route_ring: Option<HostAllocation<'a>>,
    ring_capture: bool,
    ring_pending: Vec<(usize, u32)>,
    tokens: Vec<u64>,
    layer: usize,
    capacity: u32,
    graphs: LayerGraphs<'w, 'a, BackboneRouterWeights<'a>>,
    other_graphs: LayerGraphs<'w, 'a, BackboneRouterWeights<'a>>,
    full_request: bool,
    /// Armed batch-aware re-routing rule (`CUTEAFD_DIAG_V41_BATCH_ROUTE`), else off.
    batch_route: Option<BatchRoute>,
    batch_route_kernel: Option<V41BatchRoute<'a>>,
    /// Armed row-local expert top-p rule (`EXPERT_TOPP`), else off.
    expert_topp: Option<ExpertTopp>,
    expert_topp_kernel: Option<V41ExpertTopp<'a>>,
    /// The current launch's rows (request count and phase kinds), set by the
    /// block path before `execute_ffn*`; never read when the rule is off.
    wave_rows: Option<WaveRows>,
    ready: Option<u32>,
    origin: Option<QueryBinding>,
    /// The per-layer host wait (`--host-wait`: block spins briefly, then sleeps).
    wait: std::cell::RefCell<crate::shared::memory::BlockingWait<'a>>,
}
impl<'w, 'a> BackboneRouterWave<'w, 'a> {
    pub(crate) fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn CacheAttached) -> Result<()>) -> Result<()> {
        let device = self.b(0).device_id;
        let (current, other) = if self.full_request {
            ("v41.router.remote", "v41.router.local")
        } else { ("v41.router.local", "v41.router.remote") };
        f(device, current, false, &mut self.graphs)?;
        f(device, other, false, &mut self.other_graphs)
    }

    pub fn rebind(&mut self, weights: &'w BackboneRouterWeights<'a>) -> Result<()> {
        self.invalidate();
        ensure!(
            std::ptr::eq(self.stream().library, weights.library),
            "router rebound library differs"
        );
        ensure!(self.weights.nvfp4 == weights.nvfp4,
            "router cannot rebind across expert wire formats");
        for name in BackboneRouterWeights::names(weights.layer)? {
            ensure!(
                weights.tensors.get(&name)?.device_id == self.b(0).device_id,
                "router rebound weight device differs"
            );
        }
        if !crate::shared::memory::chain::active() { self.stream().require_complete()?; }
        self.weights = weights;
        self.layer = weights.layer;
        Ok(())
    }
}
impl<'a> BackboneRouterWave<'_, 'a> {
    fn stream(&self) -> &LoadStream<'a> {
        #[cfg(test)]
        if let Some(stream) = &self.private_stream { return stream; }
        &self.storage.stream
    }

    pub(crate) fn select_window(&mut self, window: RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(!self.ring_pending.is_empty(), "router", "its route ring is undrained")?;
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows as usize
                && range.len() <= self.capacity as usize, "router window outside storage/unit");
        }
        self.invalidate();
        self.window = window;
        Ok(())
    }

    /// Device-ordered passes keep captured local routes in the ring.
    pub fn set_ring_capture(&mut self, enabled: bool) {
        self.ring_capture = enabled && self.route_ring.is_some();
        self.ring_pending.clear();
    }
    /// Whether this wave captures this layer's routes into its ring (no host
    /// read now): every remote layer, and local layers of device-ordered passes.
    /// Whether this layer's routes are read on the device only, so the router
    /// need not complete on the host: remote layers (unless route-policy
    /// tracing reads them from the staging) and, in device-ordered passes,
    /// local layers. Requires an active chain (later stages join its head).
    fn device_read(&self) -> bool {
        let trace = tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG);
        crate::shared::memory::chain::active() && if self.full_request { self.ring_capture || !trace }
            else { crate::shared::memory::chain::deferred() }
    }
    pub fn ring_capture(&self) -> bool {
        self.ring_capture && (self.full_request || crate::shared::memory::chain::deferred())
    }
    /// After a failed or cancelled pass: its ring copies complete (the pinned
    /// ring is reused) and its captures are dropped, so the router can move
    /// to another window; a failed pass's routes describe nothing.
    pub fn discard_ring(&mut self) -> Result<()> {
        if self.ring_pending.is_empty() { return Ok(()); }
        self.synchronize()?;
        self.ring_pending.clear();
        Ok(())
    }
    /// After the pass drained: every ring-captured layer's routes into `output[layer]`.
    pub fn drain_ring(&mut self, output: &mut [Vec<[u32; 6]>]) -> Result<Vec<usize>> {
        self.synchronize()?;
        let ring = match &self.route_ring { Some(ring) => ring.bytes(), None => return Ok(Vec::new()) };
        let mut layers = Vec::with_capacity(self.ring_pending.len());
        for (layer, rows) in self.ring_pending.drain(..) {
            let slot = &ring[layer * self.capacity as usize * 24..][..rows as usize * 24];
            let rows_out = output.get_mut(layer).context("ring layer outside the capture")?;
            rows_out.clear();
            rows_out.extend(slot.chunks_exact(24).map(|row| std::array::from_fn(|i|
                u32::from_ne_bytes(row[4 * i..4 * i + 4].try_into().unwrap()))));
            layers.push(layer);
        }
        Ok(layers)
    }
    pub fn set_local_mode(&mut self, local: bool) -> Result<()> {
        if self.full_request == !local { return Ok(()); }
        if !crate::shared::memory::chain::active() { self.stream().require_complete()?; }
        self.invalidate();
        std::mem::swap(&mut self.graphs, &mut self.other_graphs);
        self.full_request = !local;
        Ok(())
    }
    pub fn device_bytes(capacity: u32) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid backbone router capacity"
        );
        BackboneRouterStorage::storage_bytes(capacity, capacity)
    }
    pub(crate) fn install_expert_usage(&mut self, usage: Option<Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>) {
        self.expert_usage = usage;
    }
    /// Record which requests the next `execute_ffn*` covers, in row order. The
    /// block path calls this for every layer with the same rows it passes to
    /// the router; the rule needs the phase kinds and the request count for
    /// its `>= 2 requests` trigger. Unused (and free) when the rule is off.
    pub fn set_wave_rows(&mut self, rows: &[ExpertRow]) -> Result<()> {
        self.wave_rows = if self.batch_route.is_some() || self.expert_topp.is_some() {
            Some(WaveRows::of(rows)?)
        } else {
            None
        };
        Ok(())
    }
    /// Whether this launch re-routes: the rule is armed, the wave is a decode
    /// wave of remote layers (the only ones whose union costs Spark bytes), it
    /// is at least `min_rows` wide and it holds two or more requests. Waves of
    /// one request, prefill waves and local layers keep the router's own
    /// selection bit-exactly.
    fn batch_route_spec(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Option<BatchRoute> {
        batch_route_gate(self.batch_route, phase, self.full_request, rows, self.wave_rows)
    }
    /// Require this launch's rows when the armed rule would apply to it: a
    /// missing hook would silently disable the lever, so it is an error.
    fn require_wave_rows(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<()> {
        let needed = self.batch_route.is_some_and(|rule| batch_route_required(rule, phase, self.full_request, rows))
            || (self.expert_topp.is_some() && expert_topp_required(phase, self.full_request));
        if !needed {
            return Ok(());
        }
        let wave = self.wave_rows.context(
            "V4.1 batch route needs the wave's rows (set_wave_rows) before the router executes",
        )?;
        if wave.padded { return Ok(()); }
        ensure!(wave.rows == rows, "batch-route wave rows differ from the block");
        Ok(())
    }
    /// Apply the armed rule to this launch's selection, on the router's stream,
    /// after the router graph (or eager launch) and before any consumer of the
    /// route planes: the re-routed ids/weights are what the wave stages to the
    /// Sparks. Outside the captured graph, so captured shapes never depend on
    /// the rule and an unapplied wave enqueues nothing.
    unsafe fn apply_batch_route(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<()> {
        let Some(rule) = self.batch_route_spec(rows, phase) else { return Ok(()) };
        let kernel = self.batch_route_kernel.as_ref().context("batch route kernel absent")?;
        let names = BackboneRouterWeights::names(self.layer)?;
        let bias = self.weights.tensors.get(&names[1])?;
        let bias_vl = self.weights.tensors.get(&names[2])?;
        // SAFETY: the router's selection for these rows completed earlier on
        // this stream; scores/ids/routing are this wave's live outputs and the
        // gate biases stay bound until the next rebind (which waits for this
        // stream). The mask plane holds one byte per live row.
        unsafe {
            kernel.launch(
                self.b(2),
                bias,
                bias_vl,
                Some(self.b(1)),
                self.b(3),
                self.b(4),
                rows as usize,
                rule.keep,
                rule.pool,
                ROUTED_SCALE,
                self.stream().raw,
            )
        }
    }
    /// Mask the pruned routes of this decode/verify wave on the router's
    /// stream, after the batch rule and the usage record and before the route
    /// planes are downloaded or staged to the Sparks.
    unsafe fn apply_expert_topp(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<()> {
        let Some(rule) = self.expert_topp else { return Ok(()) };
        if !expert_topp_required(phase, self.full_request) {
            return Ok(());
        }
        let kernel = self.expert_topp_kernel.as_ref().context("expert top-p kernel absent")?;
        // SAFETY: the selection for these rows completed earlier on this
        // stream; ids/routing are this wave's live outputs, and `require_wave_rows`
        // proved the wave holds no prefill rows (masked routes are refused there).
        unsafe { kernel.launch(self.b(3), self.b(4), rows as usize, rule.p, ROUTED_SCALE, self.stream().raw) }
    }
    unsafe fn record_routes(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<()> {
        let (Some(usage), Some(phase)) = (&self.expert_usage, phase) else { return Ok(()); };
        let ids = self.b(3);
        // SAFETY: the wave owns the real router rows until this stream drains.
        unsafe { record_v41_routes(Some(usage), ids.device_id, self.layer, ids.ptr,
            rows as usize, phase, self.stream().raw) }
    }
    fn b(&self, i: usize) -> CuteafdDeviceBuffer {
        {
            #[cfg(test)]
            if self.private_stream.is_some() { return self.storage.buffers[i].buffer; }
            self.window.apply(self.storage.buffers[i].buffer, ROW_BYTES[i])
        }
    }
    pub fn inputs(&self) -> [CuteafdDeviceBuffer; 2] {
        [self.b(0), self.b(1)]
    }
    fn synchronize(&self) -> Result<()> {
        // SAFETY: the router's live stream, on the current device.
        unsafe { self.wait.borrow_mut().wait(self.stream().raw) }
    }
    fn invalidate(&mut self) {
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
    }
    fn validate(&mut self, rows: u32) -> Result<()> {
        self.invalidate();
        ensure!(
            rows > 0 && rows <= self.capacity && self.window.admits(rows as usize),
            "backbone router rows exceed capacity"
        );
        Ok(())
    }
    unsafe fn enqueue(&mut self, rows: u32) -> Result<()> {
        let names = BackboneRouterWeights::names(self.layer)?;
        unsafe {
            self.kernel.launch(
                self.b(0),
                self.weights.tensors.get(&names[0])?,
                self.weights.tensors.get(&names[1])?,
                self.weights.tensors.get(&names[2])?,
                Some(self.b(1)),
                self.b(2),
                self.b(3),
                self.b(4),
                rows as usize,
                384,
                self.stream().raw,
            )?;
            // NVFP4 consumes BF16 directly; its FP8 buffer has no consumer.
            if !self.weights.nvfp4 {
                self.input_quantizer
                    .launch(self.b(0), self.b(5), rows, self.stream().raw)?;
            }
            // Experts and the shared exchange consume the device route planes.
            // Only explicit capture/tracing downloads ids, outside this graph.
            Ok(())
        }
    }
    /// # Safety
    /// Hidden input is finite and initialized; mask bytes are 0 or 1 in the same
    /// row order. Both inputs are exclusively owned until the call drains.
    pub unsafe fn execute(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.execute_counted(rows, None) }
    }
    unsafe fn execute_counted(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.validate(rows)?;
        // The ring copy (if captured) completes with the host wait. The
        // batch-aware rule (when armed and this wave qualifies) rewrites the
        // selection before anything records or stages it.
        let launched = unsafe { self.enqueue(rows) }
            .and_then(|()| unsafe { self.apply_batch_route(rows, phase) })
            .and_then(|()| unsafe { self.record_routes(rows, phase) })
            .and_then(|()| unsafe { self.apply_expert_topp(rows, phase) })
            .and_then(|()| unsafe { self.ring_download(rows) });
        launched.and(self.synchronize())?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// Same contract as execute. Warmup is drained before capture.
    pub unsafe fn capture(&mut self, rows: u32) -> Result<()> {
        self.invalidate();
        ensure!(
            self.graphs.get_shape(self.layer, self.weights, rows).is_none(),
            "backbone router graph already captured"
        );
        unsafe {
            self.execute(rows)?;
        }
        unsafe { self.capture_ready(rows) }
    }
    pub(crate) fn capture_startup(&mut self, rows: u32) -> Result<()> {
        self.validate(rows)?;
        self.stream().require_complete()?;
        // The caller selects this layer's actual placement mode. Warming the
        // opposite bank would pin an executable that live traffic never uses.
        // SAFETY: capture records stable owned buffers and borrowed weights;
        // no kernel executes and no routes are published during startup.
        let captured = unsafe { self.capture_ready(rows) };
        let drained = self.stream().synchronize();
        captured.and(drained)
    }
    // Warmup has completed. Capture never yields with the stream in capture mode.
    unsafe fn capture_ready(&mut self, rows: u32) -> Result<()> {
        let Some(mut ticket) = self.graphs.cache_ticket(&(self.layer, rows), super::graph_policy::pinned_shape(self.b(0).device_id, rows), None) else {
            super::graph_policy::note_miss(format!("backbone_router rows={rows} layer={}", self.layer), || "graph cache selected eager".into());
            return Ok(());
        };
        self.invalidate();
        unsafe {
            ticket.capture_result(crate::shared::decode_graph::begin_capture(&self.stream().library, self.stream().raw, &ticket))?;
        }
        let launched = unsafe { self.enqueue(rows) };
        let captured = unsafe { let captured = crate::shared::decode_graph::end_capture(&self.stream().library, self.stream().raw, &mut ticket); ticket.capture_result(captured) };
        match (launched, captured) {
            (Ok(()), Ok((graph, nodes, width, spans, _))) => {
                if let Err(error) =
                    unsafe { self.graphs.cache_insert(self.layer, self.weights, rows, graph, ticket, nodes as u64, width, spans) }
                {
                    unsafe {
                        self.stream().library.cuda_graph_exec_destroy(graph)?;
                    }
                    return Err(error);
                }
                Ok(())
            }
            (Err(e), Ok((graph, _, _, _, _))) => {
                unsafe {
                    self.stream().library.cuda_graph_exec_destroy(graph)?;
                }
                Err(e)
            }
            (Ok(()), Err(error)) if cuteafd_ffi::is_small_graph(&error) => Ok(()),
            (Err(e), Err(_)) | (Ok(()), Err(e)) => Err(e),
        }
    }
    /// # Safety
    /// Same contract as execute; graph live row count must match.
    pub unsafe fn replay(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.replay_counted(rows, None) }
    }
    unsafe fn replay_counted(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.validate(rows)?;
        let Some((graph, count)) = self.graphs.cached_launch(self.layer, self.weights, rows) else {
            return unsafe { self.execute_counted(rows, phase) };
        };
        ensure!(count == rows, "backbone router captured rows differ");
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.stream().library, graph, self.stream().raw, self.graphs.launch_tally())
        };
        // Device-read routes ([`Self::device_read`]): later stages join the
        // chain; the remote layer's collect is its host wait.
        let device_read = self.device_read();
        launched
            .and_then(|()| unsafe { self.apply_batch_route(rows, phase) })
            .and_then(|()| unsafe { self.record_routes(rows, phase) })
            .and_then(|()| unsafe { self.apply_expert_topp(rows, phase) })
            .and_then(|()| unsafe { self.ring_download(rows) })
            .and_then(|()| if device_read { unsafe { crate::shared::memory::chain::finish(self.stream().library, self.stream().raw) } }
                else { self.synchronize() })
            .or_else(|error| self.synchronize().and(Err(error)))?;
        self.ready = Some(rows);
        self.output()
    }
    /// Captured routes of ring layers (remote layers, whose routes go to the
    /// Spark exchange from the device, and local layers of a device-ordered
    /// pass) download to this layer's ring slot, read once the pass drained,
    /// on every path including a cold shape.
    ///
    /// # Safety
    /// The router's outputs for `rows` rows are queued on its stream.
    unsafe fn ring_download(&mut self, rows: u32) -> Result<()> {
        if !self.ring_capture() { return Ok(()); }
        let ring = self.route_ring.as_ref().context("route ring absent")?.buffer;
        let slot = self.layer * self.capacity as usize * 24;
        let target = cuteafd_ffi::CuteafdHostBuffer {
            // SAFETY: the slot lies inside the [40][capacity][6] u32 ring.
            ptr: unsafe { ring.ptr.cast::<u8>().add(slot) }.cast(), bytes: rows as usize * 24, ..ring };
        // SAFETY: the ring is pinned and owned by this wave; read only after the pass drains.
        unsafe { self.stream().library.copy_d2h_host_buffer_async(target, self.b(3), rows as usize * 24,
            self.stream().raw)?; }
        // A cold shape runs eagerly, then replays: one entry per layer.
        self.ring_pending.retain(|&(layer, _)| layer != self.layer);
        self.ring_pending.push((self.layer, rows));
        Ok(())
    }
    /// Stage completed input on the router stream. The mask uses the beginning
    /// of the pinned request arena; explicit route diagnostics reuse it only
    /// after the producer stream consumes the mask upload.
    /// The caller must drain even if subsequent graph preparation fails.
    unsafe fn stage_inputs(&mut self, input: CuteafdDeviceBuffer, mask: &[u8]) -> Result<()> {
        ensure!(
            !mask.is_empty()
                && mask.len() <= self.capacity as usize
                && input.bytes == mask.len() * 10240
                && input.device_id == self.b(0).device_id
                && mask.iter().all(|&v| v <= 1)
                && mask.len() <= self.request_staging.buffer.bytes,
            "invalid router staged input"
        );
        // Deferred passes stage every layer's (identical) mask in its own
        // buffer: rewriting the same bytes cannot race the queued H2D.
        let source = if crate::shared::memory::chain::deferred() {
            self.mask_staging.buffer
        } else {
            self.request_staging.buffer
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                mask.as_ptr(),
                source.ptr.cast::<u8>(),
                mask.len(),
            );
        }
        let staged = (|| unsafe {
            crate::shared::memory::chain::join(self.stream().library, self.stream().raw)?;
            self.stream()
                .library
                .copy_d2d_async(self.b(0), input, input.bytes, self.stream().raw)?;
            self.stream().library.copy_host_buffer_h2d_async(
                self.b(1),
                source,
                mask.len(),
                self.stream().raw,
            )
        })();
        if staged.is_err() {
            return staged.and(self.synchronize());
        }
        Ok(())
    }
    /// # Safety
    /// The completed block input stays immutable through the copy. This wave has
    /// exclusive storage; image mask matches those tokens (0=text, 1=image).
    pub unsafe fn execute_ffn(
        &mut self,
        input: &FfnInput<'_>,
        image_mask: &[u8],
        phase: cuteafd_ffi::expert_usage::UsagePhase,
    ) -> Result<RouterOutput<'_>> {
        self.invalidate();
        ensure!(
            input.layer == self.layer
                && input.binding().layer() == self.layer
                && !input.tokens.is_empty()
                && input.tokens.len() <= self.capacity as usize
                && input.values.bytes == input.tokens.len() * 10240
                && input.values.device_id == self.b(0).device_id
                && image_mask.len() == input.tokens.len()
                && image_mask.iter().all(|&v| v <= 1),
            "backbone router block input differs"
        );
        let rows = input.tokens.len() as u32;
        self.require_wave_rows(rows, Some(phase))?;
        let executed = (|| unsafe {
            self.stage_inputs(input.values, image_mask)?;
            self.execute_selected(rows, Some(phase)).map(|_| ())
        })();
        if executed.is_err() {
            // A staged copy may precede a graph preparation failure. Always
            // drain before permitting the input or pinned arena to be reused.
            return executed.and(self.synchronize()).and_then(|_| self.output());
        }
        self.origin = Some(input.binding());
        self.tokens.extend_from_slice(input.tokens);
        self.output()
    }
    /// # Safety
    /// Same initialized finite hidden and binary-mask contract as execute.
    pub unsafe fn execute_captured(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.execute_selected(rows, None) }
    }
    unsafe fn execute_selected(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.invalidate();
        if self.window.is_windowed() || !super::graph_policy::captures_shape(rows) {
            return unsafe { self.execute_counted(rows, phase) };
        }
        if self
            .graphs
            .get_shape(self.layer, self.weights, rows)
            .is_none()
        {
            unsafe {
                self.capture(rows)?;
            }
        }
        unsafe { self.replay_counted(rows, phase) }
    }
    /// # Safety
    /// Same input contract as execute_ffn; the future retains this wave and input
    /// until completion. Cancellation drains before their storage can be reused.
    pub async unsafe fn execute_ffn_cooperative(&mut self, input: &FfnInput<'_>, image_mask: &[u8], phase: cuteafd_ffi::expert_usage::UsagePhase) -> Result<RouterOutput<'_>> {
        self.invalidate();
        ensure!(
            input.layer == self.layer
                && input.binding().layer() == self.layer
                && !input.tokens.is_empty()
                && input.tokens.len() <= self.capacity as usize
                && input.values.bytes == input.tokens.len() * 10240
                && input.values.device_id == self.b(0).device_id
                && image_mask.len() == input.tokens.len()
                && image_mask.iter().all(|&v| v <= 1),
            "backbone router block input differs"
        );
        let rows = input.tokens.len() as u32;
        self.require_wave_rows(rows, Some(phase))?;
        let cold = self.graphs.get_shape(self.layer, self.weights, rows).is_none();
        let launched = (|| unsafe {
            self.stage_inputs(input.values, image_mask)?;
            let graph = if self.window.is_windowed() { None } else { self.graphs.cached_launch(self.layer, self.weights, rows).map(|(raw, _)| raw) };
            let library = self.stream().library; let stream = self.stream().raw;
            if crate::shared::decode_graph::census::dispatch(library, stream, c"layer_row", rows as usize,
                graph, || self.enqueue(rows))? { self.graphs.record_launch(); }
            self.apply_batch_route(rows, Some(phase))?;
            self.record_routes(rows, Some(phase))?;
            self.apply_expert_topp(rows, Some(phase))
        })();
        if let Err(error) = launched { self.synchronize()?; return Err(error); }
        unsafe { self.ring_download(rows)?; }
        // Every expert that reads the routes on the device lets later stages
        // join the chain instead of the host waiting here: local layers of a
        // device-ordered pass, and every remote layer (the shared exchange
        // stages its request from the device). A host-ordered pass (1 RTX)
        // then host-waits once per remote layer at its collect, after the
        // request, shared FFN and prefetch are queued; that wait, behind this
        // router in the chain, is what its owners' per-layer rebinds rely on
        // (`LoadStream::require_complete`). Local layers of a host-ordered
        // pass keep this wait (their experts complete on the host). A cold
        // shape always completes here: its eager run precedes the capture.
        // Route-policy tracing reads routes from the pinned staging on the
        // host, so it keeps the wait too.
        let device_read = self.device_read();
        // A shape that is never captured (a prompt's tail unit) has no capture
        // to follow its eager run, so it chains like a replay instead of
        // stalling the issuing thread on every layer.
        let captures = !self.window.is_windowed() && super::graph_policy::captures_shape(rows)
            && !crate::shared::decode_graph::census::eager("layer_row");
        // SAFETY: this wave retains all queued input and output storage.
        unsafe { crate::shared::memory::chain::finish_or_wait(self.stream(),
            (!cold || !captures) && device_read).await?; }

        if cold && !self.window.is_windowed() && super::graph_policy::captures_shape(rows)
            && !crate::shared::decode_graph::census::eager("layer_row") {
            // The eager execution above already completed these inputs. Capture
            // records future launches without executing them; publish that result
            // instead of running the same work again on every cache miss.
            unsafe { self.capture_ready(rows)?; }
        }
        self.ready = Some(rows);
        self.origin = Some(input.binding());
        self.tokens.extend_from_slice(input.tokens);
        self.output()
    }
    pub fn output(&self) -> Result<RouterOutput<'_>> {
        let rows = self.ready.context("backbone router output unpublished")?;
        let b = |i: usize, n: usize| {
            let mut b = self.b(i);
            b.bytes = rows as usize * n;
            b
        };
        Ok(RouterOutput {
            layer: self.layer,
            rows,
            input: b(0, 10240),
            expert_input: b(5, 5280),
            request_nvfp4: self.weights.nvfp4,
            mask: b(1, 1),
            scores: b(2, 1536),
            ids: b(3, 24),
            routing: b(4, 24),
            tokens: &self.tokens,
            request_staging: self.request_staging.buffer,
            full_request: self.full_request,
            origin: self.origin,
            stream: self.stream().raw,
            _owner: PhantomData,
        })
    }
    /// Clear only this layer; other layers retain their captured shape.
    pub fn clear_graph(&mut self) -> Result<()> {
        self.invalidate();
        self.synchronize()?;
        unsafe {
            let current = self.graphs.remove(self.layer);
            let other = self.other_graphs.remove(self.layer);
            current.and(other)?;
        }
        Ok(())
    }
}
impl Drop for BackboneRouterWave<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.synchronize(), "backbone router");
        let current = unsafe { self.graphs.clear() };
        let other = unsafe { self.other_graphs.clear() };
        if let Err(e) = current.and(other) {
            tracing::error!(%e,"draining backbone router");
        }
    }
}

/// The next native expert request id (one process-wide sequence, so every
/// remote request is distinct).
pub(crate) fn next_request_id() -> Result<u64> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .ok().context("native expert request IDs exhausted")
}

/// Scheduler metadata in exactly the block's token order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpertRow {
    pub request_id: u64,
    pub position: u64,
    pub kind: cuteafd_transport::ExpertV2SourceKind,
    /// A trailing row added only to reach a captured verify-row graph bucket:
    /// its Spark routes are masked to invalid zero-weight entries so the
    /// remote route planner skips it.
    pub padded: bool,
}
impl RouterOutput<'_> {
    /// Whether the Spark request carries BF16 rows (NVFP4 experts) instead of FP8 wire rows.
    pub fn request_nvfp4(&self) -> bool {
        self.request_nvfp4
    }
    pub fn validate_request_rows(&self, rows: &[ExpertRow]) -> Result<QueryBinding> {
        let binding = self.binding()?;
        ensure!(
            binding.layer() == self.layer
                && rows.len() == self.rows as usize
                && self.tokens.len() == rows.len()
                && rows.iter().zip(self.tokens).all(|(r, &p)| r.position == p),
            "router request rows differ from block"
        );
        Ok(binding)
    }
    /// The remote request rows from the device buffers (tests; serving sends
    /// them from the device via `wave_sources`).
    /// # Safety
    /// The completed output and its owning stream remain exclusively borrowed
    /// until all transfers drain, including after a partial enqueue failure.
    #[cfg(test)]
    unsafe fn download_request(
        &self,
        library: &NativeLibrary,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        ensure!(self.full_request, "local router output has no remote request payload");
        let hidden_row_bytes = request_hidden_format(self.request_nvfp4).1;
        let mut hidden = vec![0; self.rows as usize * hidden_row_bytes];
        let mut ids = vec![0; self.rows as usize * 24];
        let mut weights = vec![0; self.rows as usize * 24];
        library.copy_d2h_quiescent(&mut hidden, if self.request_nvfp4 { self.input } else { self.expert_input })?;
        library.copy_d2h_quiescent(&mut ids, self.ids)?;
        library.copy_d2h_quiescent(&mut weights, self.routing)?;
        Ok((hidden, ids, weights))
    }

    /// The shared exchange's staging of this remote layer's wave: `rows x 6`
    /// route ids and gate weights, then the expert input rows in the request's
    /// wire format (FP8 K32, or BF16 for NVFP4 experts), all on the router's
    /// device and complete in the router stream's order.
    pub fn wave_sources(&self) -> Result<(crate::shared::experts::staging::RouteStaging, [CuteafdDeviceBuffer; 3])> {
        ensure!(self.full_request, "local router output has no remote request payload");
        let width = request_hidden_format(self.request_nvfp4).1;
        let layout = crate::shared::experts::staging::RouteStaging::new(self.rows as usize, 6, width)?;
        let input = if self.request_nvfp4 { self.input } else { self.expert_input };
        Ok((layout, [self.ids, self.routing, input]))
    }

    /// The worker-side builder of this layer's Spark request: the same request
    /// request bytes (one request id per
    /// call, taken now, in issue order), from the staged routes and wire rows.
    pub fn request_builder(&self, placement: u64, rows: &[ExpertRow])
        -> Result<(QueryBinding, crate::shared::spark_waves::BuildRequest)> {
        use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor};
        let binding = self.validate_request_rows(rows)?;
        ensure!(self.full_request, "local router output has no remote request payload");
        let request_id = next_request_id()?;
        let descriptors: Vec<_> = rows.iter().enumerate().map(|(i, r)| ExpertProtocolV2RowDescriptor {
            row_id: i as u64, source_kind: r.kind, source_request_id: r.request_id, token_position: r.position,
            route_offset: i as u32 * 6, route_count: 6,
        }).collect();
        let padded: Vec<usize> = rows.iter().enumerate().filter_map(|(i, r)| r.padded.then_some(i)).collect();
        let (layer, count, dtype) = (self.layer as u32, self.rows, request_hidden_format(self.request_nvfp4).0);
        Ok((binding, Box::new(move |mut routes, wire| {
            mask_padded_routes(&mut routes, &padded)?;
            let mut request = ExpertProtocolV2Request::new_bytes(request_id, placement, layer, 5120, dtype,
                descriptors, routes, wire)?;
            request.header.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            cuteafd_transport::expert::BackboneRequest::validate_owned(&request, count)?;
            Ok(request)
        })))
    }

}

#[cfg(test)]
impl BackboneRouterWeights<'_> {
    pub(crate) fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
    }
}

#[cfg(test)]
mod host_order_tests {
    use crate::shared::memory::{chain::{self, StageChain}, DeviceAllocation, HostAllocation, LoadStream};
    use anyhow::Result;

    #[test]
    fn route_readback_is_explicit_and_completion_is_device_ordered() {
        let router = include_str!("v41_backbone_router.rs");
        let enqueue = &router[router.find("    unsafe fn enqueue(&mut self, rows:").unwrap()..];
        let enqueue = &enqueue[..enqueue.find("    pub unsafe fn execute(").unwrap()];
        assert!(!enqueue.contains("copy_d2h"), "router graphs must retain device route ids");
        let capture = &router[router.find("    pub unsafe fn capture_route_ids(").unwrap()..];
        let capture = &capture[..capture.find("    pub fn binding(").unwrap()];
        assert!(capture.contains("copy_d2h_host_buffer_async"));
        assert!(capture.find("copy_d2h_host_buffer_async").unwrap() < capture.find("cuda_stream_synchronize").unwrap());
        let coordinator = include_str!("v41_experts/coordinator.rs");
        let finish = &coordinator[coordinator.find("    async unsafe fn finish_values(").unwrap()..];
        let finish = &finish[..finish.find("#[cfg(test)]").unwrap()];
        for forbidden in [".landed(", ".pull_arrived(", "yield_now", "backoff"] {
            assert!(!finish.contains(forbidden), "network completion must not poll: {forbidden}");
        }
        assert!(finish.contains("exchange.land(self.ticket, self.stream.raw)?"));
        assert!(finish.contains("finish_or_wait(self.stream, false).await?"),
            "non-deferred staging and rebinds retain their final lifetime fence");
    }

    #[test]
    fn device_landing_retains_independent_slots_and_failure_release() {
        let coordinator = include_str!("v41_experts/coordinator.rs");
        let slots = &coordinator[coordinator.find("    pub fn unlinked(").unwrap()..];
        let slots = &slots[..slots.find("    pub(crate) fn bootstrap(").unwrap()];
        assert!(slots.contains("raw: library.cuda_stream_create()?"));
        let collect = &coordinator[coordinator.find("    pub(crate) async unsafe fn collect_unit<'w>(").unwrap()..];
        let collect = &collect[..collect.find("    pub(crate) async unsafe fn unit_shared(").unwrap()];
        assert!(collect.contains("stream: &self.stream"));
        let units = include_str!("v41_target_pass/encoder_units.rs");
        let land = &units[units.find("    async fn land_experts(&mut self,").unwrap()..];
        let land = &land[..land.find("    async fn end_unit(").unwrap()];
        assert!(land.contains("self.slots[unit.slot].pass.unit_chain()?"));
        assert!(land.contains("chain.scope(self.land_experts_inner"));
        let pass = include_str!("v41_target_pass.rs");
        let chain = &pass[pass.find("    pub(super) fn unit_chain(").unwrap()..];
        assert!(chain[..chain.find("    pub(super) fn library(").unwrap()]
            .contains("chain.set_device_order(true)"));
        assert!(pass.contains("chain::watchdog("));
        assert!(pass.contains("and_then(|()| crate::shared::spark_waves::healthy())"));
        let wait = include_str!("../../shared/memory.rs");
        let wait = &wait[wait.find("    pub(crate) async fn wait(&self)").unwrap()..];
        let wait = &wait[..wait.find("impl Drop for LoadStream").unwrap()];
        assert!(wait.contains("cuda_stream_query(self.raw)?"));
        assert!(wait.contains("tokio::task::yield_now().await"));
        let waves = include_str!("../../shared/spark_waves.rs");
        assert!(waves.contains("since.elapsed() < timeout"));
        let failure = &waves[waves.find("fn finish_worker<").unwrap()..];
        let failure = &failure[..failure.find("/// A reply frame").unwrap()];
        assert!(failure.contains("health::record_failure"));
        assert!(failure.contains("release_until_closed(native, inbox, highest)"));
        let release = &waves[waves.find("    fn fail(&mut self, sequence: u32) {\n        // Descriptors first:").unwrap()..];
        let release = &release[..release.find("\n    }\n").unwrap()];
        for required in ["self.pulls.clear", "Counter::Arrived(rank)", "self.publish(sequence)"] {
            assert!(release.contains(required), "failed link must release queued waits: {required}");
        }
    }

    #[test]
    fn explicit_route_capture_reads_current_device_ids_not_stale_staging() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let ids = DeviceAllocation::new(&library, 24, crate::shared::memory::TEST)?;
        let mut staging = HostAllocation::new(&library, 24, crate::shared::memory::TEST)?;
        let mut captured = vec![[u32::MAX; 6]; 5];
        for seed in [0u32, 101, 0] {
            let expected = std::array::from_fn::<_, 6, _>(|i| seed + i as u32);
            let bytes: Vec<_> = expected.iter().flat_map(|id| id.to_ne_bytes()).collect();
            library.copy_h2d(ids.buffer, &bytes)?;
            staging.bytes_mut().fill(0xa5);
            let routed = super::RouterOutput {
                layer: 0, rows: 1, input: ids.buffer, expert_input: ids.buffer,
                request_nvfp4: false, mask: ids.buffer, scores: ids.buffer,
                ids: ids.buffer, routing: ids.buffer, tokens: &[],
                request_staging: staging.buffer, full_request: true, origin: None,
                stream: stream.raw, _owner: std::marker::PhantomData,
            };
            // SAFETY: both planes and the producer stream live through this explicit capture.
            unsafe { routed.capture_route_ids(&library, &mut captured)?; }
            assert_eq!(captured, vec![expected]);
        }
        Ok(())
    }
    #[test]
    fn host_ordered_passes_wait_once_per_layer_after_issuing_it() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.trace_stream_queries(&library)?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let storage = DeviceAllocation::new(&library, 4, crate::shared::memory::TEST)?;
        let pass = StageChain::new(&library)?;
        pass.set_device_order(false);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        runtime.block_on(pass.handle().scope(async {
            for layer in 0..2u8 {
                let before = fixture.events()?.len();
                // Router, request issue, shared FFN and reduce use the real
                // chain/wait helpers over a CPU fake stream, in serving order.
                // SAFETY: storage, source bytes and stream outlive every copy.
                unsafe {
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    chain::finish_or_wait(&stream, true).await?;
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    assert!(!fixture.events()?[before..].contains('q'),
                        "remote router must not wait before request/shared issue");
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    chain::finish_cooperative(&stream).await?;
                    chain::finish_or_wait(&stream, false).await?;
                }
                let events = fixture.events()?;
                let work = &events[before..];
                assert_eq!(work.chars().filter(|&v| v == 'q').count(), 1,
                    "one host wait per completed remote layer: {work}");
                assert!(work.rfind('Q').unwrap() < work.find('q').unwrap(),
                    "completion wait must follow all issued work: {work}");
                assert_eq!(work.chars().filter(|&v| v == 'Q').count(), 4);
                stream.require_complete()?;
            }
            let before = fixture.events()?.len();
            // Local layers retain the router's host completion point.
            // SAFETY: the same live owners retain this queued copy.
            unsafe {
                library.copy_h2d_async(storage.buffer, &[0; 4], stream.raw)?;
                chain::finish_or_wait(&stream, false).await?;
            }
            assert_eq!(&fixture.events()?[before..], "Qq");
            Ok::<_, anyhow::Error>(())
        }))?;
        pass.drain()?;
        stream.require_complete()?;
        Ok(())
    }
}

#[cfg(test)]
mod expert_usage_tests {
    use super::*;
    use cuteafd_core::expert_usage::{Geometry, Reader};
    use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice, UsagePhase};

    #[test]
    fn disabled_expert_usage_never_touches_router_operands_or_captures() {
        let captures = cuteafd_ffi::graph_capture_sites();
        for phase in [UsagePhase::Prefill, UsagePhase::Decode] {
            // SAFETY: disabled telemetry must not inspect these deliberately invalid operands.
            unsafe { record_v41_routes(None, -1, usize::MAX, std::ptr::null(),
                usize::MAX, phase, std::ptr::null_mut()).unwrap(); }
        }
        assert_eq!(cuteafd_ffi::graph_capture_sites(), captures);
    }

    #[test]
    #[ignore = "requires two CUDA GPUs, CUTEAFD_NATIVE_LIB and CUTEAFD_SNAPSHOT"]
    fn v41_expert_usage_real_router_phase_replay_and_bounded_rows() -> Result<()> {
        // SAFETY: the matching native library outlives every fixture allocation and graph.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let catalog = cuteafd_loader::read_official_v41_catalog(std::path::Path::new(
            &std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let reader = Reader::default();
        reader.configure(true, false).map_err(anyhow::Error::msg)?;
        let usage = Rc::new(ExpertUsage::new(&library, Geometry { layers: 40, experts: 384,
            topk: 6, routed_layers: (0..40).collect() },
            &[UsageDevice { logical: 0, cuda: 0 }, UsageDevice { logical: 1, cuda: 1 }], reader.clone())?);
        let mut expected_prefill = vec![0u64; 40 * 384];
        let mut expected_decode = vec![0u64; 40 * 384];
        for (device, layer) in [(0, 2), (1, 20)] {
            library.cuda_set_device(device)?;
            let weights = BackboneRouterWeights::load(&library, &catalog, layer, usize::MAX, 1 << 20)?;
            let capacity = 2768;
            let mut wave = weights.wave(capacity, usize::MAX)?;
            wave.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            wave.install_expert_usage(Some(usage.clone()));
            wave.set_local_mode(true)?;
            let [input, mask] = wave.inputs();
            let hidden = (0..capacity as usize * 5120).flat_map(|i| {
                let x = ((i * 7 % 31) as f32 - 15.0) / 128.0;
                ((x.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect::<Vec<_>>();
            library.copy_h2d(input, &hidden)?;
            library.copy_h2d(mask, &vec![0; capacity as usize])?;
            // Warmup and cold capture use the uncounted low-level entrypoint.
            // SAFETY: all capacity rows and masks are initialized and wave-owned.
            unsafe { wave.execute_captured(13)?; }
            let graph = wave.graphs.get_shape(layer, &weights, 13).unwrap().0;
            let captures = cuteafd_ffi::graph_capture_sites();
            for phase in [UsagePhase::Prefill, UsagePhase::Decode, UsagePhase::Decode, UsagePhase::Decode] {
                // SAFETY: the real launch uses 13 initialized rows, never capacity 144.
                let output = unsafe { wave.execute_selected(13, Some(phase))? };
                let mut ids = vec![0; 13 * 24];
                library.copy_d2h_quiescent(&mut ids, output.ids)?;
                let expected = match phase { UsagePhase::Prefill => &mut expected_prefill,
                    UsagePhase::Decode => &mut expected_decode };
                for bytes in ids.chunks_exact(4) {
                    let expert = u32::from_ne_bytes(bytes.try_into().unwrap()) & 511;
                    ensure!(expert < 384, "router selected invalid expert");
                    expected[layer * 384 + expert as usize] += 1;
                }
                assert_eq!(wave.graphs.get_shape(layer, &weights, 13).unwrap().0, graph);
            }
            assert_eq!(cuteafd_ffi::graph_capture_sites(), captures);
            // Each tally covers only live rows, including a full prefill unit;
            // metadata and poison in the capacity suffix must not affect counts.
            for rows in [0, 129, 2752] {
                let words = (0..capacity as usize * 6).map(|i| if i < rows * 6 {
                    (i % 384) as u32 | 0xa000_0000
                } else { 383 }).collect::<Vec<_>>();
                let bytes = words.iter().flat_map(|n| n.to_ne_bytes()).collect::<Vec<_>>();
                library.copy_h2d(wave.b(3), &bytes)?;
                // SAFETY: rows complete ID rows remain live on this wave's stream.
                unsafe { wave.record_routes(rows as u32, Some(UsagePhase::Prefill))?; }
                wave.synchronize()?;
                for &word in &words[..rows * 6] { expected_prefill[layer * 384 + (word & 511) as usize] += 1; }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let value = reader.snapshot();
        ensure!(value["error"].is_null(), "snapshot worker failed");
        let total = &value["windows"]["total"];
        assert_eq!(total["prefill_routed_rows"], serde_json::json!(expected_prefill));
        assert_eq!(total["decode_routed_rows"], serde_json::json!(expected_decode));
        assert_eq!(expected_prefill.iter().sum::<u64>(), 2 * (13 + 129 + 2752) * 6);
        assert_eq!(expected_decode.iter().sum::<u64>(), 2 * 3 * 13 * 6);
        library.cuda_set_device(0)?;
        Ok(())
    }
}

#[cfg(test)]
mod storage_bytes_tests {
    use super::*;
    #[test]
    fn router_storage_bytes_equal_planned_allocations() -> Result<()> {
        for unit in [4096, 2752, 2048] {
            assert_eq!(BackboneRouterStorage::storage_bytes(8192, unit)?,
                BackboneRouterStorage::allocation_sizes(8192).into_iter().sum::<usize>());
        }
        Ok(())
    }
}

#[cfg(test)]
mod shared_storage_tests {
    use super::*;
    use crate::shared::memory::chain::StageChain;
    fn run(ordered: bool) -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let catalog = cuteafd_loader::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let weights = BackboneRouterWeights::load(&lib, &catalog, 2, usize::MAX, 1 << 20)?;
        let (rows, unit, reserve) = (13usize, 16u32, 48u32);
        let inputs = [0, 1].map(|seed| -> Result<_> {
            let hidden: Vec<u8> = (0..rows * 5120).flat_map(|i| {
                let f = ((i * 7 + seed * 11) % 29) as f32 / 32.0 - 0.4;
                ((f.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect();
            let source = DeviceAllocation::new(&lib, hidden.len(), crate::shared::memory::TEST)?;
            lib.copy_h2d(source.buffer, &hidden)?; Ok(source)
        }).into_iter().collect::<Result<Vec<_>>>()?;
        let read = |wave: &BackboneRouterWave<'_, '_>| -> Result<Vec<Vec<u8>>> {
            (0..6).map(|i| {
                let mut bytes = vec![0; rows * ROW_BYTES[i]];
                lib.copy_d2h_quiescent(&mut bytes, wave.b(i))?; Ok(bytes)
            }).collect()
        };
        let mut expected = Vec::new();
        for source in &inputs {
            let mut wave = weights.wave(unit, usize::MAX)?;
            lib.copy_h2d(wave.b(0), &vec![0; unit as usize * 10240])?;
            lib.copy_h2d(wave.b(1), &vec![0; unit as usize])?;
            unsafe { lib.copy_d2d_async(wave.b(0), source.buffer, source.buffer.bytes, wave.stream().raw)?; }
            unsafe { wave.execute(rows as u32)?; }
            expected.push(read(&wave)?);
        }
        assert_ne!(expected[0][2], expected[1][2]);
        let storage = BackboneRouterStorage::new(&lib, reserve, unit)?;
        PRIVATE_ALIAS.with(|flag| flag.set(!ordered));
        let built = (|| -> Result<_> { Ok([weights.on_storage(storage.clone())?, weights.on_storage(storage.clone())?]) })();
        PRIVATE_ALIAS.with(|flag| flag.set(false));
        let mut slots = built?;
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.select_window(RowWindow::within(i * unit as usize..i * unit as usize + rows, reserve as usize)?)?;
            slot.set_ring_capture(true);
            lib.copy_h2d(slot.b(1), &vec![0; rows])?;
        }
        let chains = [StageChain::new(&lib)?, StageChain::new(&lib)?];
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        // Warm the exact shared kernels and pinned D2H paths before gating.
        for (i, slot) in slots.iter_mut().enumerate() {
            unsafe {
                lib.copy_d2d_async(slot.b(0), inputs[i].buffer, rows * 10240, slot.stream().raw)?;
                slot.enqueue(rows as u32)?;
                slot.ring_download(rows as u32)?;
            }
            slot.synchronize()?;
            slot.ring_pending.clear();
        }
        let mut gate = None;
        for i in 0..2 {
            runtime.block_on(chains[i].handle().scope(async {
                let slot = &mut slots[i]; let stream = slot.stream().raw;
                // SAFETY: sources and planes outlive both chains and the gate.
                unsafe {
                    crate::shared::memory::chain::join(&lib, stream)?;
                    lib.copy_d2d_async(slot.b(0), inputs[i].buffer, rows * 10240, stream)?;
                    if i == 0 { gate = Some(cuteafd_ffi::test_support::CudaStreamGate::new(&lib, stream)?); }
                    slot.enqueue(rows as u32)?;
                    slot.ring_download(rows as u32)?;
                    crate::shared::memory::chain::finish(&lib, stream)
                }
            }))?;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if ordered { 2 } else { 10 });
        let mut done = false;
        while std::time::Instant::now() < deadline {
            if unsafe { lib.cuda_stream_query(slots[1].stream().raw)? } { done = true; break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(done, !ordered, "router B completion before gate release");
        drop(gate);
        for chain in &chains { chain.drain()?; }
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.synchronize()?;
            let got = read(slot)?;
            if ordered || i == 1 { assert_eq!(got, expected[i]); }
            else { assert_ne!(got, expected[i], "negative control failed to detect aliased planes"); }
            let mut ring = vec![Vec::new(); 40];
            assert_eq!(slot.drain_ring(&mut ring)?, vec![2]);
            let route_bytes: Vec<u8> = ring[2].iter().flat_map(|row| row.iter().flat_map(|id| id.to_ne_bytes())).collect();
            assert_eq!(route_bytes, got[3]);
        }
        eprintln!("PASS router shared storage ordered={ordered}, B_completed_before_gate={done}");
        Ok(())
    }
    #[test]
    #[ignore = "requires snapshot, native library and CUDA"]
    fn router_shared_planes_match_private_runs_behind_gate() -> Result<()> {
        for _ in 0..3 { run(true)?; } Ok(())
    }
    #[test]
    #[ignore = "requires snapshot, native library and CUDA"]
    fn router_private_streams_and_aliased_planes_clobber_gated_run() -> Result<()> {
        for _ in 0..3 { run(false)?; } Ok(())
    }
}

/// Host model of `cuteafd_v41_batch_route` (the OEA rule), used by the CPU
/// tests and as the readable specification of the device kernel.
#[cfg(test)]
pub(crate) mod batch_route_reference {
    /// Re-route one wave in place. `scores` is `[rows, experts]` of activated
    /// sqrtsoftplus scores (bias excluded), `bias` is `[experts]`; `ids` and
    /// `routing` are `[rows, 6]`. Keeps each row's top `keep` picks, prefers
    /// experts of the wave's core (the union of every row's top `keep`) among
    /// the row's top `pool` by biased score, in rank order, then falls back to
    /// the row's own ranks. Weights are the rank-order renormalisation the
    /// router uses, times `scale`.
    pub(super) fn reroute(
        experts: usize,
        scores: &[f32],
        bias: &[f32],
        ids: &mut [[u32; 6]],
        routing: &mut [[f32; 6]],
        keep: usize,
        pool: usize,
        scale: f32,
    ) {
        let rows = ids.len();
        assert!(keep >= 1 && keep < 6 && (6..=12).contains(&pool) && scores.len() == rows * experts);
        let rank = |row: usize| -> Vec<u32> {
            let mut order: Vec<u32> = (0..experts as u32).collect();
            order.sort_by(|&a, &b| {
                let ka = scores[row * experts + a as usize] + bias[a as usize];
                let kb = scores[row * experts + b as usize] + bias[b as usize];
                kb.partial_cmp(&ka).unwrap().then(a.cmp(&b))
            });
            order
        };
        let mut core = vec![false; experts];
        for row in 0..rows {
            for &expert in &rank(row)[..keep] {
                core[expert as usize] = true;
            }
        }
        for row in 0..rows {
            let order = rank(row);
            let mut chosen = [0u32; 6];
            let mut weight = [0f32; 6];
            let mut count = 0;
            for &expert in &order[..keep] {
                chosen[count] = expert;
                weight[count] = scores[row * experts + expert as usize];
                count += 1;
            }
            let mut used = vec![false; pool];
            for (index, &expert) in order.iter().enumerate().take(pool).skip(keep) {
                if count == 6 {
                    break;
                }
                if core[expert as usize] {
                    chosen[count] = expert;
                    weight[count] = scores[row * experts + expert as usize];
                    count += 1;
                    used[index] = true;
                }
            }
            for (index, &expert) in order.iter().enumerate().take(pool).skip(keep) {
                if count == 6 {
                    break;
                }
                if used[index] {
                    continue;
                }
                chosen[count] = expert;
                weight[count] = scores[row * experts + expert as usize];
                count += 1;
            }
            let mut total = 0f32;
            for value in weight {
                total += value;
            }
            for ((id, weight_out), (&expert, &score)) in ids[row]
                .iter_mut()
                .zip(routing[row].iter_mut())
                .zip(chosen.iter().zip(weight.iter()))
            {
                *id = expert;
                *weight_out = score / (total + 1e-20) * scale;
            }
        }
    }

    /// A skewed synthetic wave: `hot` experts carry most of the mass, the rest
    /// is uniform noise, and each row's selection is the router's top-6 by
    /// biased score with the router's own weights. `requests` is reported only
    /// to mirror the harness; the rule itself does not read it.
    pub(super) fn wave(rows: usize, hot: usize, seed: u32) -> (Vec<f32>, Vec<f32>, Vec<[u32; 6]>, Vec<[f32; 6]>) {
        const EXPERTS: usize = 384;
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let bias: Vec<f32> = (0..EXPERTS).map(|_| (next() - 0.5) * 0.05).collect();
        let mut scores = vec![0f32; rows * EXPERTS];
        let mut ids = vec![[0u32; 6]; rows];
        let mut routing = vec![[0f32; 6]; rows];
        for row in 0..rows {
            for expert in 0..EXPERTS {
                let mass = if expert < hot { 2.5 * (1.0 - expert as f32 / hot as f32) } else { 0.0 };
                scores[row * EXPERTS + expert] = mass + next();
            }
            let mut order: Vec<u32> = (0..EXPERTS as u32).collect();
            order.sort_by(|&a, &b| {
                let ka = scores[row * EXPERTS + a as usize] + bias[a as usize];
                let kb = scores[row * EXPERTS + b as usize] + bias[b as usize];
                kb.partial_cmp(&ka).unwrap().then(a.cmp(&b))
            });
            let mut selected = [0f32; 6];
            for slot in 0..6 {
                ids[row][slot] = order[slot];
                selected[slot] = scores[row * EXPERTS + order[slot] as usize];
            }
            let mut total = 0f32;
            for value in selected {
                total += value;
            }
            for slot in 0..6 {
                routing[row][slot] = selected[slot] / (total + 1e-20) * super::ROUTED_SCALE;
            }
        }
        (scores, bias, ids, routing)
    }

    pub(super) fn union(ids: &[[u32; 6]]) -> usize {
        let mut seen: Vec<u32> = ids.iter().flatten().copied().collect();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }
}

pub(crate) fn mask_padded_routes(
    routes: &mut [cuteafd_transport::ExpertProtocolV2RouteEntry], padded: &[usize],
) -> Result<()> {
    for &row in padded {
        for slot in 0..6 {
            let route = routes.get_mut(row * 6 + slot)
                .context("padded Spark request route is missing")?;
            route.expert_id = u32::MAX;
            route.gate_weight = 0.0;
        }
    }
    Ok(())
}

#[cfg(test)]
mod batch_route_tests {
    use super::batch_route_reference::{reroute, union, wave};
    use super::{BatchRoute, WaveRows, BATCH_ROUTE_ENV, ROUTED_SCALE};

    #[test]
    fn parser_arms_only_a_valid_rule() {
        assert_eq!(BatchRoute::parse("").unwrap(), None);
        assert_eq!(BatchRoute::parse("off").unwrap(), None);
        assert_eq!(BatchRoute::parse("0").unwrap(), None);
        assert_eq!(
            BatchRoute::parse("4,12,9").unwrap(),
            Some(BatchRoute { keep: 4, pool: 12, min_rows: 9 })
        );
        assert_eq!(
            BatchRoute::parse(" 3 , 8 , 16 ").unwrap(),
            Some(BatchRoute { keep: 3, pool: 8, min_rows: 16 })
        );
        for bad in ["4,12", "4,12,9,1", "6,12,9", "0,12,9", "4,5,9", "4,13,9", "4,12,1", "x,12,9"] {
            assert!(BatchRoute::parse(bad).is_err(), "{bad} must be rejected");
        }
        assert_eq!(BATCH_ROUTE_ENV, "CUTEAFD_DIAG_V41_BATCH_ROUTE");
    }

    #[test]
    fn wave_rows_count_requests_and_reject_non_decode_rows() {
        use cuteafd_transport::ExpertV2SourceKind;
        let row = |request_id: u64, kind| super::ExpertRow { request_id, position: 0, kind, padded: false };
        let padded = |request_id: u64, kind| super::ExpertRow {
            request_id, position: 9, kind, padded: true,
        };
        let decode = ExpertV2SourceKind::Decode;
        assert_eq!(
            WaveRows::of(&[row(7, decode), row(7, ExpertV2SourceKind::MtpVerify), row(8, decode)]).unwrap(),
            WaveRows { rows: 3, requests: 2, padded: false }
        );
        // Padded rows are excluded from the counts and mark the wave ineligible.
        assert_eq!(
            WaveRows::of(&[row(7, decode), row(8, decode), padded(8, decode)]).unwrap(),
            WaveRows { rows: 2, requests: 2, padded: true }
        );
        // The internal bench path's decode rows re-route like served decode.
        assert_eq!(
            WaveRows::of(&[row(7, ExpertV2SourceKind::Benchmark), row(8, ExpertV2SourceKind::Benchmark)])
                .unwrap()
                .requests,
            2
        );
        assert_eq!(WaveRows::of(&[row(7, decode), row(7, decode)]).unwrap().requests, 1);
        assert!(WaveRows::of(&[row(7, ExpertV2SourceKind::Prefill)]).is_err());
        assert!(WaveRows::of(&[]).is_err());
    }

    #[test]
    fn padded_routes_are_masked_and_missing_route_fails() {
        use cuteafd_transport::ExpertProtocolV2RouteEntry;
        let mut routes: Vec<_> = (0..12).map(|index| ExpertProtocolV2RouteEntry {
            row_index: index / 6, expert_id: index % 6, gate_weight: 0.5,
        }).collect();
        super::mask_padded_routes(&mut routes, &[1]).unwrap();
        for slot in 0..6 {
            assert_eq!(routes[slot].expert_id, slot as u32);
            assert_eq!(routes[6 + slot].expert_id, u32::MAX);
            assert_eq!(routes[6 + slot].gate_weight, 0.0);
        }
        assert!(super::mask_padded_routes(&mut routes, &[2]).is_err());
    }

    #[test]
    fn expert_topp_parses_p_and_off_and_rejects_the_rest() {
        use super::{expert_topp_required, ExpertTopp, ExpertToppSetting};
        assert_eq!(ExpertToppSetting::DEFAULT, "0.85");
        assert_eq!(ExpertToppSetting::parse("0.85").unwrap(), ExpertToppSetting(Some(ExpertTopp { p: 0.85 })));
        assert_eq!(ExpertToppSetting::parse(" 0.9 ").unwrap(), ExpertToppSetting(Some(ExpertTopp { p: 0.9 })));
        assert_eq!(ExpertToppSetting::parse("off").unwrap(), ExpertToppSetting(None));
        assert_eq!(ExpertToppSetting::parse("1").unwrap(), ExpertToppSetting(None));
        assert_eq!(ExpertToppSetting::parse("1.0").unwrap(), ExpertToppSetting(None));
        for bad in ["", "0", "1.5", "-0.2", "x", "0.8,raw", "NaN", "inf"] {
            assert!(ExpertToppSetting::parse(bad).is_err(), "{bad}");
        }
        use cuteafd_ffi::expert_usage::UsagePhase;
        assert!(expert_topp_required(Some(UsagePhase::Decode), true));
        assert!(!expert_topp_required(Some(UsagePhase::Decode), false));
        assert!(!expert_topp_required(Some(UsagePhase::Prefill), true));
        assert!(!expert_topp_required(None, true));
    }

    #[test]
    fn gate_keeps_single_request_prefill_local_and_narrow_waves_bit_exact() {
        use super::batch_route_gate;
        use cuteafd_ffi::expert_usage::UsagePhase;
        let rule = Some(BatchRoute { keep: 4, pool: 12, min_rows: 9 });
        let multi = Some(WaveRows { rows: 15, requests: 3, padded: false });
        // The only applying cell.
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 15, multi), rule);
        // Padded waves never re-route, even with multiple requests and width.
        let padded = Some(WaveRows { rows: 15, requests: 3, padded: true });
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 15, padded), None);
        // One request of 15 rows (e.g. a long verify wave) must not move.
        let single = Some(WaveRows { rows: 15, requests: 1, padded: false });
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 15, single), None);
        // Prefill (both by phase and by a wave that names no decode rows).
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Prefill), true, 15, multi), None);
        // A local (5090) layer costs no Spark bytes.
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), false, 15, multi), None);
        // Narrow wave, and a wave that is wider than the launch (stale descriptor).
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 8, Some(WaveRows { rows: 8, requests: 3, padded: false })), None);
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 15, Some(WaveRows { rows: 16, requests: 3, padded: false })), None);
        // Raw/test launches carry no phase or no descriptor.
        assert_eq!(batch_route_gate(rule, None, true, 15, multi), None);
        assert_eq!(batch_route_gate(rule, Some(UsagePhase::Decode), true, 15, None), None);
        // Disarmed.
        assert_eq!(batch_route_gate(None, Some(UsagePhase::Decode), true, 15, multi), None);
    }

    #[test]
    fn reroute_shrinks_the_union_and_keeps_the_kept_picks() {
        let (scores, bias, mut ids, mut routing) = wave(15, 24, 7);
        let before = union(&ids);
        let kept: Vec<[u32; 4]> = ids.iter().map(|row| [row[0], row[1], row[2], row[3]]).collect();
        reroute(384, &scores, &bias, &mut ids, &mut routing, 4, 12, ROUTED_SCALE);
        let after = union(&ids);
        assert!(after < before, "union {before} -> {after}");
        assert!(
            (after as f64) <= (before as f64) * 0.8,
            "expected a clear union cut, {before} -> {after}"
        );
        for (row, kept) in ids.iter().zip(kept) {
            assert_eq!(&row[..4], &kept[..], "kept picks moved");
        }
    }

    #[test]
    fn reroute_weights_renormalise_and_ids_stay_distinct() {
        let (scores, bias, mut ids, mut routing) = wave(24, 24, 11);
        reroute(384, &scores, &bias, &mut ids, &mut routing, 3, 8, ROUTED_SCALE);
        for row in 0..ids.len() {
            let mut unique = ids[row];
            unique.sort_unstable();
            let mut distinct = unique.to_vec();
            distinct.dedup();
            assert_eq!(distinct.len(), 6, "row {row} repeats an expert");
            let total: f32 = routing[row].iter().sum();
            assert!((total - ROUTED_SCALE).abs() <= 1e-5, "row {row} weighs {total}");
            // Every weight shares one denominator: score[slot] / weight[slot]
            // is the same for all six slots of a row.
            let ratio = |slot: usize| {
                scores[row * 384 + ids[row][slot] as usize] / routing[row][slot]
            };
            for slot in 1..6 {
                let (a, b) = (ratio(0), ratio(slot));
                assert!((a - b).abs() <= 1e-3 * a.abs().max(1.0), "row {row} slot {slot}");
            }
        }
    }

    #[test]
    fn single_request_waves_are_invariant() {
        // Two identical rows (one request's verified rows): the core is the
        // row's own top-4 and its ranks 5..12 are already in rank order, so
        // nothing moves and the weights stay the router's own bits.
        let (scores, bias, ids, routing) = wave(1, 24, 3);
        let mut ids = vec![ids[0]; 2];
        let mut routing = vec![routing[0]; 2];
        let scores: Vec<f32> = scores.iter().copied().chain(scores.iter().copied()).collect();
        let (expected_ids, expected_routing) = (ids.clone(), routing.clone());
        reroute(384, &scores, &bias, &mut ids, &mut routing, 4, 12, ROUTED_SCALE);
        assert_eq!(ids, expected_ids);
        assert_eq!(routing, expected_routing);
    }
}
