//! Paged committed-history FP4 index scoring over explicit logical candidates.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Scores = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    *const u64,
    *const u64,
    *const u64,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    u64,
    *mut c_void,
) -> i32;
type Overlay = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    *const u64,
    *const u64,
    *const u64,
    *mut f32,
    *const u8,
    *const u8,
    i32,
    i32,
    i32,
    i32,
    u64,
    u64,
    *mut c_void,
) -> i32;
type OverlayV2 = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const u16,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *mut f32,
    *const u8,
    *const u8,
    i32,
    i32,
    i32,
    i32,
    i32,
    u64,
    u64,
    i32,
    i32,
    u64,
    *mut c_void,
) -> i32;
pub struct V41IndexScores<'a> {
    _library: &'a NativeLibrary,
    scores: Scores,
    overlay: Overlay,
    overlay_v2: OverlayV2,
}
impl NativeLibrary {
    pub fn v41_index_scores(&self) -> Result<V41IndexScores<'_>> {
        // Optional in older ABI-compatible native libraries. Prewarm AOT before capture.
        if let Ok(initialize) = unsafe { self.lib.get::<unsafe extern "C" fn() -> i32>(b"cuteafd_v41_index_scores_initialize") } {
            let status = unsafe { initialize() };
            anyhow::ensure!(status == 0, "V4.1 index scorer initialization failed: {status}");
        }
        Ok(V41IndexScores {
            _library: self,
            scores: unsafe { *self.lib.get(b"cuteafd_v41_index_scores")? },
            overlay: unsafe { *self.lib.get(b"cuteafd_v41_index_scores_overlay")? },
            overlay_v2: unsafe { *self.lib.get(b"cuteafd_v41_index_scores_overlay_v2")? },
        })
    }
}
impl V41IndexScores<'_> {
    pub const FLAG_IMPLICIT_POS: u32 = 1;
    pub const FLAG_PARTIAL_TILE: u32 = 2;
    pub const FLAG_ROW_BOUND: u32 = 4;
    pub const FLAG_IMPLICIT_BLOCKS: u32 = 8;
    pub const FLAG_Q_BF16: u32 = 16;
    /// # Safety
    /// Initialized packed Q [queries,32,64]/E8M0 [queries,32,4], BF16 head
    /// weights [queries,32], key values/scales [capacity,64/4], U32 pages
    /// [slots,stride], U64 committed lengths [slots], metadata [queries,2]
    /// (slot,causal rows) and logical candidates [queries,candidates] are live
    /// on the stream device. Output FP32 [queries,candidates] is disjoint.
    /// Dequantized values and weights must be finite. Validate request leases
    /// before launch, and serialize with cache publication/release. Candidates
    /// outside the causal/committed/table bounds produce -infinity.
    pub unsafe fn execute(
        &self,
        q: CuteafdDeviceBuffer,
        qs: CuteafdDeviceBuffer,
        weights: CuteafdDeviceBuffer,
        keys: CuteafdDeviceBuffer,
        ks: CuteafdDeviceBuffer,
        pages: CuteafdDeviceBuffer,
        lengths: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer,
        positions: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        queries: usize,
        candidates: usize,
        slots: usize,
        stride: usize,
        capacity: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries)
                && (1..=16384).contains(&candidates)
                && (1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots)
                && (1..=4096).contains(&stride)
                && (1..=67108864).contains(&capacity),
            "invalid index scoring shape"
        );
        for (b, n) in [
            (q, queries * 2048),
            (qs, queries * 128),
            (weights, queries * 64),
            (keys, capacity * 64),
            (ks, capacity * 4),
            (pages, slots * stride * 4),
            (lengths, slots * 8),
            (metadata, queries * 16),
            (positions, queries * candidates * 8),
            (output, queries * candidates * 4),
        ] {
            ensure!(
                !b.ptr.is_null() && b.bytes >= n && b.device_id == q.device_id,
                "index score buffer is null, undersized or on another device"
            );
        }
        let status = unsafe {
            (self.scores)(
                q.ptr.cast(),
                qs.ptr.cast(),
                weights.ptr.cast(),
                keys.ptr.cast(),
                ks.ptr.cast(),
                pages.ptr.cast(),
                lengths.ptr.cast(),
                metadata.ptr.cast(),
                positions.ptr.cast(),
                output.ptr.cast(),
                queries as i32,
                candidates as i32,
                slots as i32,
                stride as i32,
                capacity as u64,
                stream,
            )
        };
        ensure!(status == 0, "native index scoring status {status}");
        Ok(())
    }
    /// # Safety
    /// Same finite device inputs and cache serialization as execute, plus immutable
    /// proposal values/scales [proposal_capacity,64/4]. Metadata [queries,6] is
    /// (slot,causal rows,committed start,proposal count,proposal offset,proposal step). The caller
    /// validates lease, owner, version and row mapping before launch; start must
    /// equal the device committed length. Malformed descriptors yield -infinity.
    /// Unaccepted proposal rows remain separate from committed storage.
    pub unsafe fn execute_overlay(
        &self,
        q: CuteafdDeviceBuffer,
        qs: CuteafdDeviceBuffer,
        weights: CuteafdDeviceBuffer,
        keys: CuteafdDeviceBuffer,
        ks: CuteafdDeviceBuffer,
        pages: CuteafdDeviceBuffer,
        lengths: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer,
        positions: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        proposals: CuteafdDeviceBuffer,
        proposal_scales: CuteafdDeviceBuffer,
        proposal_capacity: usize,
        queries: usize,
        candidates: usize,
        slots: usize,
        stride: usize,
        capacity: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries)
                && (1..=16384).contains(&candidates)
                && (1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots)
                && (1..=4096).contains(&stride)
                && (1..=67108864).contains(&capacity)
                && (1..=4096).contains(&proposal_capacity),
            "invalid index scoring shape"
        );
        for (b, n) in [
            (q, queries * 2048),
            (qs, queries * 128),
            (weights, queries * 64),
            (keys, capacity * 64),
            (ks, capacity * 4),
            (pages, slots * stride * 4),
            (lengths, slots * 8),
            (metadata, queries * 48),
            (proposals, proposal_capacity * 64),
            (proposal_scales, proposal_capacity * 4),
            (positions, queries * candidates * 8),
            (output, queries * candidates * 4),
        ] {
            ensure!(
                !b.ptr.is_null() && b.bytes >= n && b.device_id == q.device_id,
                "index score buffer is null, undersized or on another device"
            );
        }
        let status = unsafe {
            (self.overlay)(
                q.ptr.cast(),
                qs.ptr.cast(),
                weights.ptr.cast(),
                keys.ptr.cast(),
                ks.ptr.cast(),
                pages.ptr.cast(),
                lengths.ptr.cast(),
                metadata.ptr.cast(),
                positions.ptr.cast(),
                output.ptr.cast(),
                proposals.ptr.cast(),
                proposal_scales.ptr.cast(),
                queries as i32,
                candidates as i32,
                slots as i32,
                stride as i32,
                capacity as u64,
                proposal_capacity as u64,
                stream,
            )
        };
        ensure!(status == 0, "native index scoring status {status}");
        Ok(())
    }
    /// # Safety
    /// Same finite inputs, cache serialization and proposal contract as
    /// execute_overlay. `q_bf16` selects the decoded BF16 query plane when
    /// present (the Q_BF16 flag is set automatically). `positions` is nullable
    /// only with `FLAG_IMPLICIT_POS` (column col has position begin+col), and is
    /// an i32 blocks[queries,2048] list with `FLAG_IMPLICIT_BLOCKS` (requires
    /// row_group=1 and selection_lengths). `selection_lengths` is [queries] u64
    /// per-row causal bounds, required by FLAG_ROW_BOUND and
    /// FLAG_IMPLICIT_BLOCKS. `max_length` is a single u64 device scalar,
    /// required by FLAG_PARTIAL_TILE (invalid with FLAG_IMPLICIT_BLOCKS).
    /// row_group in {1,2,4,8} shares one key decode across rows whose candidate
    /// positions, slot and descriptor match and whose causal bounds differ.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_overlay_v2(
        &self,
        q: CuteafdDeviceBuffer,
        qs: CuteafdDeviceBuffer,
        q_bf16: Option<CuteafdDeviceBuffer>,
        weights: CuteafdDeviceBuffer,
        keys: CuteafdDeviceBuffer,
        ks: CuteafdDeviceBuffer,
        pages: CuteafdDeviceBuffer,
        lengths: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer,
        positions: Option<CuteafdDeviceBuffer>,
        selection_lengths: Option<CuteafdDeviceBuffer>,
        max_length: Option<CuteafdDeviceBuffer>,
        output: CuteafdDeviceBuffer,
        proposals: CuteafdDeviceBuffer,
        proposal_scales: CuteafdDeviceBuffer,
        proposal_capacity: usize,
        queries: usize,
        candidates: usize,
        count: usize,
        slots: usize,
        stride: usize,
        capacity: usize,
        row_group: usize,
        flags: u32,
        begin: u64,
        stream: *mut c_void,
    ) -> Result<()> {
        let flags = flags | if q_bf16.is_some() { Self::FLAG_Q_BF16 } else { 0 };
        ensure!(
            (1..=4096).contains(&queries)
                && (1..=16384).contains(&candidates)
                && (1..=candidates).contains(&count)
                && (1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots)
                && (1..=4096).contains(&stride)
                && (1..=67108864).contains(&capacity)
                && (1..=4096).contains(&proposal_capacity)
                && [1usize, 2, 4, 8].contains(&row_group)
                && flags <= 31
                && (flags & Self::FLAG_IMPLICIT_BLOCKS == 0 || row_group == 1)
                && !(flags & Self::FLAG_ROW_BOUND != 0
                    && ((flags & Self::FLAG_IMPLICIT_POS) == 0
                        || (flags & Self::FLAG_IMPLICIT_BLOCKS) != 0)),
            "invalid extended index scoring shape"
        );
        ensure!(
            keys.ptr as usize % 16 == 0
                && proposals.ptr as usize % 16 == 0
                && ks.ptr as usize % 4 == 0
                && proposal_scales.ptr as usize % 4 == 0,
            "index score key/proposal buffer alignment differs"
        );
        let check = |b: CuteafdDeviceBuffer, n: usize| {
            ensure!(
                !b.ptr.is_null() && b.bytes >= n && b.device_id == q.device_id,
                "index score buffer is null, undersized or on another device"
            );
            Ok::<(), anyhow::Error>(())
        };
        for (b, n) in [
            (q, queries * 2048),
            (qs, queries * 128),
            (weights, queries * 64),
            (keys, capacity * 64),
            (ks, capacity * 4),
            (pages, slots * stride * 4),
            (lengths, slots * 8),
            (metadata, queries * 48),
            (proposals, proposal_capacity * 64),
            (proposal_scales, proposal_capacity * 4),
            (output, queries * candidates * 4),
        ] {
            check(b, n)?;
        }
        let boards = flags & Self::FLAG_IMPLICIT_BLOCKS != 0;
        let implicit = flags & Self::FLAG_IMPLICIT_POS != 0;
        let q_bf16 = if flags & Self::FLAG_Q_BF16 != 0 {
            let b = q_bf16.ok_or_else(|| anyhow::anyhow!("index score BF16 query missing"))?;
            check(b, queries * 8192)?;
            ensure!(b.ptr as usize % 4 == 0, "index score BF16 query alignment differs");
            Some(b)
        } else {
            None
        };
        let positions = if boards {
            let b = positions.ok_or_else(|| anyhow::anyhow!("index score candidate blocks missing"))?;
            check(b, queries * 8192)?;
            ensure!(b.ptr as usize % 8 == 0, "index score candidate blocks alignment differs");
            Some(b)
        } else if implicit {
            None
        } else {
            let b = positions.ok_or_else(|| anyhow::anyhow!("index score positions missing"))?;
            check(b, queries * candidates * 8)?;
            ensure!(b.ptr as usize % 8 == 0, "index score positions alignment differs");
            Some(b)
        };
        let selection_lengths = if flags
            & (Self::FLAG_ROW_BOUND | Self::FLAG_IMPLICIT_BLOCKS)
            != 0
        {
            let b = selection_lengths.ok_or_else(|| anyhow::anyhow!("index score selection lengths missing"))?;
            check(b, queries * 8)?;
            ensure!(b.ptr as usize % 8 == 0, "index score selection lengths alignment differs");
            Some(b)
        } else {
            if let Some(b) = selection_lengths {
                check(b, queries * 8)?;
                ensure!(b.ptr as usize % 8 == 0, "index score selection lengths alignment differs");
            }
            None
        };
        let max_length = if flags & Self::FLAG_PARTIAL_TILE != 0 && !boards {
            let b = max_length.ok_or_else(|| anyhow::anyhow!("index score max length missing"))?;
            check(b, 8)?;
            ensure!(b.ptr as usize % 8 == 0, "index score max length alignment differs");
            Some(b)
        } else {
            if let Some(b) = max_length {
                check(b, 8)?;
                ensure!(b.ptr as usize % 8 == 0, "index score max length alignment differs");
            }
            None
        };
        let status = unsafe {
            (self.overlay_v2)(
                q.ptr.cast(),
                qs.ptr.cast(),
                q_bf16.map_or(std::ptr::null(), |b| b.ptr.cast()),
                weights.ptr.cast(),
                keys.ptr.cast(),
                ks.ptr.cast(),
                pages.ptr.cast(),
                lengths.ptr.cast(),
                metadata.ptr.cast(),
                positions.map_or(std::ptr::null(), |b| b.ptr.cast()),
                selection_lengths.map_or(std::ptr::null(), |b| b.ptr.cast()),
                max_length.map_or(std::ptr::null(), |b| b.ptr.cast()),
                output.ptr.cast(),
                proposals.ptr.cast(),
                proposal_scales.ptr.cast(),
                queries as i32,
                candidates as i32,
                count as i32,
                slots as i32,
                stride as i32,
                capacity as u64,
                proposal_capacity as u64,
                row_group as i32,
                flags as i32,
                begin,
                stream,
            )
        };
        ensure!(status == 0, "native index scoring status {status}");
        Ok(())
    }
}
