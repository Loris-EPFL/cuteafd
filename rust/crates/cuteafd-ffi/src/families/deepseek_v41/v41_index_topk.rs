//! Bounded top-512 reduction across disjoint index candidate tiles.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;
type TopK = unsafe extern "C" fn(
    *const f32,
    *const u64,
    *mut u64,
    *mut c_void,
    u64,
    *mut i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type ExtTopK = unsafe extern "C" fn(
    *const f32,
    *const u64,
    *mut u64,
    *mut c_void,
    u64,
    *mut i32,
    *const u64,
    i32,
    i32,
    u64,
    i32,
    u32,
    *mut c_void,
) -> i32;
type RadixTopK = unsafe extern "C" fn(
    *const f32,
    *const u64,
    *mut u64,
    *mut i32,
    *const u64,
    i32,
    i32,
    u64,
    i32,
    u32,
    *mut c_void,
) -> i32;
type FusedBlocks = unsafe extern "C" fn(
    *const f32,
    *const u64,
    *mut u64,
    *mut i32,
    i32,
    i32,
    u64,
    i32,
    u32,
    *mut c_void,
) -> i32;
/// Bit flags shared with `cuteafd_v41_index_topk.h`.
pub const FLAG_IMPLICIT_POS: u32 = 1;
pub const FLAG_PARTIAL_TILE: u32 = 2;
pub const FLAG_ROW_BOUND: u32 = 4;
pub const FLAG_IMPLICIT_BLOCKS: u32 = 8;
pub struct V41IndexTopK<'a> {
    _library: &'a NativeLibrary,
    topk: TopK,
    blocks: TopK,
    topk_ext: ExtTopK,
    blocks_ext: ExtTopK,
    radix: RadixTopK,
    fused: FusedBlocks,
}
impl NativeLibrary {
    pub fn v41_index_topk(&self) -> Result<V41IndexTopK<'_>> {
        Ok(V41IndexTopK {
            _library: self,
            topk: unsafe { *self.lib.get(b"cuteafd_v41_index_top512")? },
            blocks: unsafe { *self.lib.get(b"cuteafd_v41_index_top2048_blocks")? },
            topk_ext: unsafe { *self.lib.get(b"cuteafd_v41_index_top512_ext")? },
            blocks_ext: unsafe { *self.lib.get(b"cuteafd_v41_index_top2048_blocks_ext")? },
            radix: unsafe { *self.lib.get(b"cuteafd_v41_index_top512_radix")? },
            fused: unsafe { *self.lib.get(b"cuteafd_v41_index_top2048_blocks_fused")? },
        })
    }
}
impl V41IndexTopK<'_> {
    pub fn scratch_bytes(queries: usize, candidates: usize) -> Result<usize> {
        Self::scratch_for(queries, candidates, 512)
    }
    pub fn block_scratch_bytes(queries: usize, candidates: usize) -> Result<usize> {
        Self::scratch_for(queries, candidates, 2048)
    }
    fn scratch_for(queries: usize, candidates: usize, k: usize) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&queries) && (1..=16384).contains(&candidates),
            "invalid index top-k shape"
        );
        Ok(queries * candidates.div_ceil(2 * k) * k * 8 * 2)
    }
    fn check_buffers(device: i32, buffers: &[(CuteafdDeviceBuffer, usize)]) -> Result<()> {
        for &(b, n) in buffers {
            ensure!(
                !b.ptr.is_null() && b.bytes >= n && b.device_id == device,
                "index top-k buffer is null, undersized or on another device"
            );
        }
        Ok(())
    }
    /// # Safety
    /// FP32 scores/U64 logical positions [queries,candidates], opaque U64 carry
    /// [queries,512], scratch and I32 output [queries,512] are disjoint, live on
    /// the stream device. All valid candidate positions are unique across the
    /// complete search. reset=true starts a new search; reset=false requires
    /// carry initialized by a prior update with identical query bindings/count.
    /// Serialize carry/scratch use, and reset after changing requests or inputs.
    /// Output contains ascending selected positions followed by -1 padding.
    pub unsafe fn update(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: CuteafdDeviceBuffer,
        carry: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        queries: usize,
        candidates: usize,
        reset: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            self.update_impl(
                scores, positions, carry, scratch, output, queries, candidates, reset, stream,
                self.topk, 512,
            )
        }
    }
    /// # Safety
    /// Same lifetime/disjointness/unique-candidate requirements as update, but
    /// positions are block IDs below 131072 and carry/output have width 2048.
    /// Never mix row-selection and block-selection accumulators. The newest
    /// reachable block's score must already be pinned by candidate_block_max.
    pub unsafe fn update_blocks(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: CuteafdDeviceBuffer,
        carry: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        queries: usize,
        candidates: usize,
        reset: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            self.update_impl(
                scores,
                positions,
                carry,
                scratch,
                output,
                queries,
                candidates,
                reset,
                stream,
                self.blocks,
                2048,
            )
        }
    }
    unsafe fn update_impl(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: CuteafdDeviceBuffer,
        carry: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        queries: usize,
        candidates: usize,
        reset: bool,
        stream: *mut c_void,
        op: TopK,
        k: usize,
    ) -> Result<()> {
        let bytes = Self::scratch_for(queries, candidates, k)?;
        let device = scores.device_id;
        Self::check_buffers(device, &[
            (scores, queries * candidates * 4),
            (positions, queries * candidates * 8),
            (carry, queries * k * 8),
            (scratch, bytes),
            (output, queries * k * 4),
        ])?;
        let status = unsafe {
            (op)(
                scores.ptr.cast(),
                positions.ptr.cast(),
                carry.ptr.cast(),
                scratch.ptr,
                scratch.bytes as u64,
                output.ptr.cast(),
                queries as i32,
                candidates as i32,
                i32::from(reset),
                stream,
            )
        };
        ensure!(status == 0, "native index top-k status {status}");
        Ok(())
    }
    /// # Safety
    /// Extended CUB top-512 with implicit positions (flags bit0), device partial
    /// count (bit1), row bound (bit2) or candidate blocks (bit3). See header.
    /// Carry/scratch/output keep the original CUB layout; width is the row stride
    /// and scratch is sized for the full width.
    pub unsafe fn update_ext(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: Option<CuteafdDeviceBuffer>,
        carry: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        lengths: Option<CuteafdDeviceBuffer>,
        queries: usize,
        width: usize,
        begin: u64,
        reset: bool,
        flags: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries) && (1..=16384).contains(&width)
                && (flags & !(FLAG_IMPLICIT_POS | FLAG_PARTIAL_TILE | FLAG_ROW_BOUND | FLAG_IMPLICIT_BLOCKS)) == 0
                && !((flags & FLAG_IMPLICIT_POS) != 0 && (flags & FLAG_IMPLICIT_BLOCKS) != 0),
            "invalid extended index top-k shape"
        );
        let bytes = Self::scratch_for(queries, width, 512)?;
        let device = scores.device_id;
        Self::check_buffers(device, &[
            (scores, queries * width * 4),
            (carry, queries * 512 * 8),
            (scratch, bytes),
            (output, queries * 512 * 4),
        ])?;
        let blocks_mode = flags & FLAG_IMPLICIT_BLOCKS != 0;
        let positions = match (positions, flags & FLAG_IMPLICIT_POS != 0) {
            (None, true) => None,
            (Some(b), _) => {
                Self::check_buffers(device, &[(
                    b,
                    if blocks_mode { queries * 2048 * 4 } else { queries * width * 8 },
                )])?;
                Some(b)
            }
            (None, false) => anyhow::bail!("extended index top-k requires positions"),
        };
        let need_lengths =
            flags & (FLAG_PARTIAL_TILE | FLAG_ROW_BOUND | FLAG_IMPLICIT_BLOCKS) != 0;
        let lengths = match lengths {
            Some(b) => {
                let n = queries * 8 + if flags & FLAG_PARTIAL_TILE != 0 { 8 } else { 0 };
                Self::check_buffers(device, &[(b, n)])?;
                Some(b)
            }
            None => None,
        };
        if need_lengths {
            ensure!(lengths.is_some(), "extended index top-k requires lengths");
        }
        let status = unsafe {
            (self.topk_ext)(
                scores.ptr.cast(),
                positions.map_or(std::ptr::null(), |b| b.ptr.cast()),
                carry.ptr.cast(),
                scratch.ptr,
                scratch.bytes as u64,
                output.ptr.cast(),
                lengths.map_or(std::ptr::null(), |b| b.ptr.cast()),
                queries as i32,
                width as i32,
                begin,
                i32::from(reset),
                flags,
                stream,
            )
        };
        ensure!(status == 0, "native extended index top-k status {status}");
        Ok(())
    }
    /// # Safety
    /// Extended CUB block top-2048 with device partial count (flags bit1);
    /// positions are U64 block IDs, blocks is the row stride/candidate capacity.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn update_blocks_ext(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: Option<CuteafdDeviceBuffer>,
        carry: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        lengths: Option<CuteafdDeviceBuffer>,
        queries: usize,
        blocks: usize,
        begin: u64,
        reset: bool,
        flags: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries) && (1..=4096).contains(&blocks)
                && (flags & !FLAG_PARTIAL_TILE) == 0,
            "invalid extended index block top-k shape"
        );
        let bytes = Self::scratch_for(queries, blocks, 2048)?;
        let device = scores.device_id;
        Self::check_buffers(device, &[
            (scores, queries * blocks * 4),
            (carry, queries * 2048 * 8),
            (scratch, bytes),
            (output, queries * 2048 * 4),
        ])?;
        let positions = positions.ok_or_else(|| anyhow::anyhow!("missing block ids"))?;
        Self::check_buffers(device, &[(positions, queries * blocks * 8)])?;
        let need_lengths = flags & FLAG_PARTIAL_TILE != 0;
        let lengths = lengths.filter(|b| !b.ptr.is_null());
        if let Some(b) = lengths {
            let n = queries * 8 + if need_lengths { 8 } else { 0 };
            Self::check_buffers(device, &[(b, n)])?;
        }
        if need_lengths {
            ensure!(lengths.is_some(), "extended index block top-k requires lengths");
        }
        let status = unsafe {
            (self.blocks_ext)(
                scores.ptr.cast(),
                positions.ptr.cast(),
                carry.ptr.cast(),
                scratch.ptr,
                scratch.bytes as u64,
                output.ptr.cast(),
                lengths.map_or(std::ptr::null(), |b| b.ptr.cast()),
                queries as i32,
                blocks as i32,
                begin,
                i32::from(reset),
                flags,
                stream,
            )
        };
        ensure!(status == 0, "native extended index block top-k status {status}");
        Ok(())
    }
    /// # Safety
    /// Single-launch cluster radix top-512. No global scratch. Carry is K packed
    /// U64 keys sorted ascending position with zero padding (see header).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn update_radix(
        &self,
        scores: CuteafdDeviceBuffer,
        positions: Option<CuteafdDeviceBuffer>,
        carry: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        lengths: Option<CuteafdDeviceBuffer>,
        queries: usize,
        width: usize,
        begin: u64,
        reset: bool,
        flags: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries) && (1..=16384).contains(&width)
                && (flags & !(FLAG_IMPLICIT_POS | FLAG_PARTIAL_TILE | FLAG_ROW_BOUND | FLAG_IMPLICIT_BLOCKS)) == 0
                && !((flags & FLAG_IMPLICIT_POS) != 0 && (flags & FLAG_IMPLICIT_BLOCKS) != 0),
            "invalid radix index top-k shape"
        );
        let device = scores.device_id;
        Self::check_buffers(device, &[
            (scores, queries * width * 4),
            (carry, queries * 512 * 8),
            (output, queries * 512 * 4),
        ])?;
        let blocks_mode = flags & FLAG_IMPLICIT_BLOCKS != 0;
        let positions = match (positions, flags & FLAG_IMPLICIT_POS != 0) {
            (None, true) => None,
            (Some(b), _) => {
                Self::check_buffers(device, &[(
                    b,
                    if blocks_mode { queries * 2048 * 4 } else { queries * width * 8 },
                )])?;
                Some(b)
            }
            (None, false) => anyhow::bail!("radix index top-k requires positions"),
        };
        let need_lengths =
            flags & (FLAG_PARTIAL_TILE | FLAG_ROW_BOUND | FLAG_IMPLICIT_BLOCKS) != 0;
        let lengths = match lengths {
            Some(b) => {
                let n = queries * 8 + if flags & FLAG_PARTIAL_TILE != 0 { 8 } else { 0 };
                Self::check_buffers(device, &[(b, n)])?;
                Some(b)
            }
            None => None,
        };
        if need_lengths {
            ensure!(lengths.is_some(), "radix index top-k requires lengths");
        }
        let status = unsafe {
            (self.radix)(
                scores.ptr.cast(),
                positions.map_or(std::ptr::null(), |b| b.ptr.cast()),
                carry.ptr.cast(),
                output.ptr.cast(),
                lengths.map_or(std::ptr::null(), |b| b.ptr.cast()),
                queries as i32,
                width as i32,
                begin,
                i32::from(reset),
                flags,
                stream,
            )
        };
        ensure!(status == 0, "native radix index top-k status {status}");
        Ok(())
    }
    /// # Safety
    /// Fused layer-20 block max + top-2048 radix select. lengths holds per-row
    /// causal bounds plus max_length for partial tiles (flags bit1).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn update_blocks_fused(
        &self,
        scores: CuteafdDeviceBuffer,
        lengths: CuteafdDeviceBuffer,
        carry: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        queries: usize,
        width: usize,
        begin: u64,
        reset: bool,
        flags: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&queries) && (1..=16384).contains(&width)
                && (flags & !(FLAG_PARTIAL_TILE | FLAG_ROW_BOUND)) == 0,
            "invalid fused index block top-k shape"
        );
        let device = scores.device_id;
        Self::check_buffers(device, &[
            (scores, queries * width * 4),
            (lengths, queries * 8 + if flags & FLAG_PARTIAL_TILE != 0 { 8 } else { 0 }),
            (carry, queries * 2048 * 8),
            (output, queries * 2048 * 4),
        ])?;
        let status = unsafe {
            (self.fused)(
                scores.ptr.cast(),
                lengths.ptr.cast(),
                carry.ptr.cast(),
                output.ptr.cast(),
                queries as i32,
                width as i32,
                begin,
                i32::from(reset),
                flags,
                stream,
            )
        };
        ensure!(status == 0, "native fused index block top-k status {status}");
        Ok(())
    }
}
