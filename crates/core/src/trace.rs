//! The raw trace format of `--record-raw`: a header line, then one [`Tick`] per
//! line.

use std::io::BufRead;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::samples::{GpuScope, Tick};

pub const TRACE_FORMAT_VERSION: u32 = 1;

/// First line of a trace file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceHeader {
    pub calibrate_trace: u32,
    pub calibrate_version: String,
    pub backend: String,
    pub metrics_source: String,
    pub scope: GpuScope,
    #[serde(default)]
    pub interval_secs: Option<f64>,
}

/// Read a whole trace (header optional, for hand-written fixtures).
pub fn read(input: impl BufRead) -> Result<(Option<TraceHeader>, Vec<Tick>)> {
    let mut header = None;
    let mut ticks = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.with_context(|| format!("line {} is not readable", n + 1))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if n == 0 && line.contains("\"calibrate_trace\"") {
            let h: TraceHeader = serde_json::from_str(line).context("invalid trace header")?;
            if h.calibrate_trace > TRACE_FORMAT_VERSION {
                bail!(
                    "trace format v{} is newer than this calibrate supports (v{})",
                    h.calibrate_trace,
                    TRACE_FORMAT_VERSION
                );
            }
            header = Some(h);
            continue;
        }
        let tick: Tick =
            serde_json::from_str(line).with_context(|| format!("line {}: invalid tick", n + 1))?;
        ticks.push(tick);
    }
    if ticks.is_empty() {
        bail!("the trace contains no samples");
    }
    Ok((header, ticks))
}
