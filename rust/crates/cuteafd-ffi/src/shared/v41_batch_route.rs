//! Batch-aware expert re-routing (OEA-style) over one decode wave's router
//! selection: `CUTEAFD_DIAG_V41_BATCH_ROUTE=keep,pool,min_rows`.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Launch = unsafe extern "C" fn(
    *mut f32,
    *const f32,
    *const f32,
    *const u8,
    *mut u32,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
pub const EXPERTS: usize = 384;
pub const TOPK: usize = 6;
pub struct V41BatchRoute<'a> {
    _library: &'a NativeLibrary,
    launch: Launch,
}
impl NativeLibrary {
    pub fn v41_batch_route(&self) -> Result<V41BatchRoute<'_>> {
        Ok(V41BatchRoute {
            _library: self,
            launch: unsafe { *self.lib.get::<Launch>(b"cuteafd_v41_batch_route")? },
        })
    }
}
impl V41BatchRoute<'_> {
    /// # Safety
    /// The router's scores/ids/routing planes complete and stay live on the
    /// stream's device, in the wave's row order; the biases stay live through
    /// completion. Buffers must not overlap their inputs and outputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        scores: CuteafdDeviceBuffer,
        bias: CuteafdDeviceBuffer,
        bias_vl: CuteafdDeviceBuffer,
        image_mask: Option<CuteafdDeviceBuffer>,
        ids: CuteafdDeviceBuffer,
        routing: CuteafdDeviceBuffer,
        rows: usize,
        keep: usize,
        pool: usize,
        scale: f32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (2..=4096).contains(&rows)
                && (1..TOPK).contains(&keep)
                && (TOPK..=12).contains(&pool)
                && scale > 0.0,
            "invalid batch-route geometry"
        );
        for (view, bytes) in [
            (scores, rows * EXPERTS * 4),
            (bias, EXPERTS * 4),
            (bias_vl, EXPERTS * 4),
            (ids, rows * TOPK * 4),
            (routing, rows * TOPK * 4),
        ] {
            ensure!(
                !view.ptr.is_null() && view.bytes >= bytes,
                "invalid batch-route buffer"
            );
        }
        if let Some(mask) = image_mask {
            ensure!(
                !mask.ptr.is_null() && mask.bytes >= rows,
                "invalid batch-route image mask"
            );
        }
        let status = unsafe {
            (self.launch)(
                scores.ptr.cast(),
                bias.ptr.cast(),
                bias_vl.ptr.cast(),
                image_mask.map_or(std::ptr::null(), |m| m.ptr.cast()),
                ids.ptr.cast(),
                routing.ptr.cast(),
                rows as i32,
                keep as i32,
                pool as i32,
                scale,
                stream,
            )
        };
        self._library
            .status_to_result("native batch route", status)?;
        Ok(())
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    #[test]
    fn geometry_guards_reject_the_rule_outside_its_contract() -> Result<()> {
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn launch(
            _: *mut f32, _: *const f32, _: *const f32, _: *const u8, _: *mut u32, _: *mut f32,
            _: i32, _: i32, _: i32, _: f32, _: *mut c_void,
        ) -> i32 {
            98
        }
        let kernel = V41BatchRoute { _library: &library, launch };
        let b = CuteafdDeviceBuffer {
            ptr: std::ptr::NonNull::<u16>::dangling().as_ptr().cast(),
            bytes: 4096 * EXPERTS * 4,
            device_id: 0,
            flags: 0,
        };
        // SAFETY: the injected entry point never dereferences synthetic buffers.
        unsafe {
            for (rows, keep, pool, scale) in [
                (0, 4, 12, 1.5f32),
                (1, 4, 12, 1.5),
                (2, 0, 12, 1.5),
                (2, 6, 12, 1.5),
                (2, 4, 5, 1.5),
                (2, 4, 13, 1.5),
                (2, 4, 12, 0.0),
            ] {
                assert!(kernel
                    .launch(b, b, b, None, b, b, rows, keep, pool, scale, std::ptr::null_mut())
                    .is_err());
            }
            crate::tests::assert_draft_native_failure(
                kernel.launch(b, b, b, None, b, b, 9, 4, 12, 1.5, std::ptr::null_mut()));
        }
        Ok(())
    }
}
