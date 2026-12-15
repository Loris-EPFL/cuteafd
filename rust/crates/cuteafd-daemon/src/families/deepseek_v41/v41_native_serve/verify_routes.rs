//! Opt-in per-lane-round verify route diagnostic
//! (`CUTEAFD_DIAG_V41_VERIFY_ROUTES`): one JSONL record per V4.1 speculative
//! lane round with the requests, the route rows the verification pass read,
//! and the drafter's raw confidence logits per draft position.
//!
//! It exists for the offline priced-verify study: `SPECULATION_TRACE` holds
//! the calibrated probabilities, outcomes and timings per round, but it logs
//! only the planned (kept + explore + copy) positions and no expert routes.
//! This record carries every verification row's top-k experts per layer
//! (including the anchor row), the request ids and row counts in batch order,
//! and the drafter's raw head logits for every drafted position (the policy
//! deliberately drops positions past the cut, but the drafter computed all of
//! them). The analysis joins its records with `SPECULATION_TRACE` by lane and
//! round order; `accepted` is accepted drafts (anchor excluded).
//!
//! Off by default. `CUTEAFD_DIAG_V41_VERIFY_ROUTES=off|0` or unset leaves the
//! pass capture exactly as it was (`Capture.routes == false`). `on|1` writes
//! `verify-routes-HOST.jsonl` inside `CUTEAFD_PROFILE_DIR` (the launcher
//! mounts that directory and passes it); an absolute path writes there
//! directly. Enabling routes turns on the router's route capture and host
//! readback for those passes, which perturbs timing and must not be used for
//! speed measurements. Serialization happens on the shared trace writer
//! thread; the caller only copies the captured rows.
use crate::shared::speculation_trace::Trace;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const ENV: &str = "CUTEAFD_DIAG_V41_VERIFY_ROUTES";

/// One request row of a lane round. `rows` includes the anchor row;
/// `accepted` counts accepted drafts (anchor excluded); `logits` is the
/// drafter's raw confidence head over every drafted position (width slots,
/// empty when the request was not drafted).
#[derive(serde::Serialize)]
pub(crate) struct RequestLog {
    pub id: u64,
    pub rows: u32,
    pub accepted: u32,
    pub censored: bool,
    pub logits: Vec<f32>,
}

#[derive(serde::Serialize)]
struct RoundLog {
    r#type: &'static str,
    unix_ns: u64,
    seq: u64,
    lane: usize,
    requests: Vec<RequestLog>,
    /// Layer-major top-k expert ids: `layers[layer][row][k]`, rows in batch
    /// order (the concatenation of `requests[].rows`).
    layers: Vec<Vec<[u32; 6]>>,
}

fn safe_name(host: &str) -> String {
    let name: String = host.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect();
    if name.is_empty() { "unknown".into() } else { name }
}

fn path_from_env() -> Result<Option<PathBuf>> {
    let value = match std::env::var(ENV) {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };
    let trimmed = value.trim();
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty() || matches!(lower.as_str(), "0" | "off" | "false" | "no") {
        return Ok(None);
    }
    if trimmed.starts_with('/') {
        return Ok(Some(PathBuf::from(trimmed)));
    }
    if matches!(lower.as_str(), "1" | "on" | "true" | "yes") {
        let directory = std::env::var("CUTEAFD_PROFILE_DIR")
            .ok().filter(|directory| !directory.is_empty())
            .with_context(|| format!("{ENV}=on needs CUTEAFD_PROFILE_DIR (PROFILE_DIR)"))?;
        let host = std::env::var("CUTEAFD_PROFILE_HOST").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
        return Ok(Some(Path::new(&directory).join(format!("verify-routes-{}.jsonl", safe_name(&host)))));
    }
    anyhow::bail!("{ENV} must be on/off, 1/0 or an absolute JSONL path, not {value:?}");
}

fn initialize() -> Option<Trace> {
    match path_from_env() {
        Ok(Some(path)) => match Trace::open_path(&path)
            .with_context(|| format!("{ENV} {}", path.display())) {
            Ok(trace) => {
                tracing::info!(path = %path.display(), "verify route diagnostic on");
                Some(trace)
            }
            Err(error) => {
                tracing::error!("verify route diagnostic disabled: {error:#}");
                None
            }
        },
        Ok(None) => None,
        Err(error) => {
            tracing::error!("verify route diagnostic disabled: {error:#}");
            None
        }
    }
}

static TRACE: LazyLock<Option<Trace>> = LazyLock::new(initialize);

fn open() -> Option<&'static Trace> { TRACE.as_ref() }

/// Whether the diagnostic is configured and open. A single `LazyLock` load
/// when off; opens the trace once on first use.
pub(crate) fn enabled() -> bool { open().is_some() }

/// Queue one lane round's requests and captured layer routes for the writer.
pub(crate) fn record(lane: usize, requests: Vec<RequestLog>, routes: &[Vec<[u32; 6]>]) -> Result<()> {
    let Some(trace) = open() else { return Ok(()) };
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let unix_ns = SystemTime::now().duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos().min(u64::MAX as u128) as u64);
    let layers: Vec<Vec<[u32; 6]>> = routes.iter().map(|rows| rows.to_vec()).collect();
    trace.write(RoundLog {
        r#type: "verify_route_round",
        unix_ns,
        seq: SEQ.fetch_add(1, Ordering::Relaxed),
        lane,
        requests,
        layers,
    }).context("writing verify route round")
}
