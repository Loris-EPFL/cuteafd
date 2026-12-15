//! Row-local routed-expert top-p pruning over one decode wave's router
//! selection: `CUTEAFD_DIAG_V41_EXPERT_TOPP=p[,raw]`.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Launch = unsafe extern "C" fn(*mut u32, *mut f32, i32, f32, i32, *mut c_void) -> i32;
pub const TOPK: usize = 6;
pub struct V41ExpertTopp<'a> {
    _library: &'a NativeLibrary,
    launch: Launch,
}
impl NativeLibrary {
    pub fn v41_expert_topp(&self) -> Result<V41ExpertTopp<'_>> {
        Ok(V41ExpertTopp {
            _library: self,
            launch: unsafe { *self.lib.get::<Launch>(b"cuteafd_v41_expert_topp")? },
        })
    }
}
impl V41ExpertTopp<'_> {
    /// # Safety
    /// The router's ids/routing planes complete and stay live on the stream's
    /// device, in the wave's row order, and the wave carries decode or verify
    /// rows only (masked routes are refused on prefill rows).
    pub unsafe fn launch(
        &self,
        ids: CuteafdDeviceBuffer,
        routing: CuteafdDeviceBuffer,
        rows: usize,
        p: f32,
        renorm: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&rows) && p > 0.0 && p < 1.0,
            "invalid expert top-p geometry"
        );
        for view in [ids, routing] {
            ensure!(
                !view.ptr.is_null() && view.bytes >= rows * TOPK * 4,
                "invalid expert top-p buffer"
            );
        }
        let status = unsafe {
            (self.launch)(
                ids.ptr.cast(),
                routing.ptr.cast(),
                rows as i32,
                p,
                i32::from(renorm),
                stream,
            )
        };
        self._library.status_to_result("native expert top-p", status)?;
        Ok(())
    }
}
