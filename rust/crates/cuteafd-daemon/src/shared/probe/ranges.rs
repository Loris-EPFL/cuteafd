//! Opt-in NVTX ranges for serving profiles (`CUTEAFD_DIAG_V41_NSYS_RANGES=1`).
//!
//! Disabled by default: each call checks one cached environment flag and, when
//! off, allocates nothing and opens no range. Enabled only for a diagnostic
//! launch wrapped by `PROFILE=nsys`; behaviour and outputs are unchanged.
use cuteafd_ffi::NativeLibrary;
use std::ffi::CString;
use std::sync::LazyLock;

static ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("CUTEAFD_DIAG_V41_NSYS_RANGES").ok().as_deref() == Some("1")
});

fn enabled() -> bool {
    *ON
}

/// An open NVTX range; it closes on the thread when dropped.
pub(crate) struct Range<'a>(Option<&'a NativeLibrary>);

impl Drop for Range<'_> {
    fn drop(&mut self) {
        if let Some(library) = self.0 {
            if let Err(error) = library.nvtx_range_pop() {
                tracing::debug!(%error, "NVTX range pop");
            }
        }
    }
}

/// Opens range `name()` while `CUTEAFD_DIAG_V41_NSYS_RANGES=1`; otherwise nothing.
#[inline]
pub(crate) fn range<'a>(library: &'a NativeLibrary, name: impl FnOnce() -> String) -> Range<'a> {
    if !enabled() {
        return Range(None);
    }
    match CString::new(name())
        .map_err(anyhow::Error::from)
        .and_then(|name| library.nvtx_range_push(&name))
    {
        Ok(()) => Range(Some(library)),
        Err(error) => {
            tracing::debug!(%error, "NVTX range push");
            Range(None)
        }
    }
}
