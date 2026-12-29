//! The parts of calibrate that need no operating system: the GPU spec table, the
//! analysis of samples, reports and the fine-tuning planner. The command line and
//! the website both use this crate, so they cannot give different answers.

pub mod analysis;
pub mod gpu_specs;
pub mod load;
pub mod metrics;
pub mod plan;
pub mod report;
pub mod samples;
pub mod session;
pub mod trace;
pub mod units;

/// Recorded in every snapshot. The command line has the same version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
