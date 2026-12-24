//! Data collection: GPU backends, process-tree CPU accounting, the Python
//! training hook, and trace replay.
//!
//! A collector thread produces one [`Tick`] per sampling interval. The types
//! live in `calibrate-core`, next to the analysis that reads them.

#[cfg(target_os = "macos")]
pub mod apple_gpu;
pub mod cpu;
// The NVIDIA backend compiles everywhere (so it is unit-tested on every
// platform) but is only selected at runtime on Linux.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub mod dcgm;
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub mod gpm;
pub mod hook;
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub mod nvml;
pub mod proc_tree;
pub mod replay;
pub mod runner;

pub use calibrate_core::samples::*;

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
