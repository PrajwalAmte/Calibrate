//! The parts of calibrate that need no operating system: the GPU spec table and
//! the fine-tuning planner. The command line and the web planner both use this
//! crate, so they cannot give different answers.

pub mod gpu_specs;
pub mod plan;
pub mod units;
