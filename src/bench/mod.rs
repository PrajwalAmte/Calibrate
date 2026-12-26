//! `calibrate bench`: the same model on every inference runtime installed.

pub mod compare;
mod format;
pub mod harness;
mod llamacpp;
#[cfg(target_os = "macos")]
mod metal;
mod python;
pub mod runtime;
mod stats;

use serde::{Deserialize, Serialize};

pub use format::ModelFormat;
pub use stats::BenchStats;

/// A single benchmarked (runtime, batch_size) combination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchResult {
    pub runtime: String,
    pub batch_size: u32,
    pub stats: BenchStats,
    /// Peak memory of the runtime (MiB); see `memory_source`.
    pub peak_memory_mib: f64,
    /// Same as `peak_memory_mib`, because every runtime starts from nothing.
    /// Kept for programs that read saved reports.
    pub memory_delta_mib: f64,
    pub load_time_ms: u64,
    /// Always 0. Kept for programs that read saved reports.
    pub warmup_stable_at: u32,
    /// The latencies varied too much (`cv` over 0.20) to be trusted.
    pub flagged_unreliable: bool,
    /// The runtime ran out of memory at this batch size.
    pub oom: bool,
    /// A microbenchmark that does not run the model (never recommended).
    #[serde(default)]
    pub synthetic: bool,
    /// What `peak_memory_mib` measures: "device" (the runtime's GPU allocator),
    /// "host_rss" (the resident memory of its process) or "none" (unknown).
    #[serde(default)]
    pub memory_source: String,
}

/// A runtime that was not benchmarked, with the reason why.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedRuntime {
    pub name: String,
    pub reason: String,
}

/// The recommended (runtime, batch_size) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recommendation {
    pub runtime: String,
    pub batch_size: u32,
    /// Plain-English explanation of why this configuration was chosen.
    pub rationale: String,
}

/// The complete output of a `calibrate bench` run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub model_path: String,
    pub optimize_for: String,
    pub results: Vec<BenchResult>,
    pub skipped: Vec<SkippedRuntime>,
    pub recommendation: Option<Recommendation>,
    pub ran_at: jiff::Timestamp,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn result(runtime: &str, batch_size: u32, p99_ms: f64) -> BenchResult {
        BenchResult {
            runtime: runtime.into(),
            batch_size,
            stats: BenchStats::new(vec![(p99_ms * 1e3) as u64; 100], 50.0),
            peak_memory_mib: 512.0,
            memory_delta_mib: 512.0,
            load_time_ms: 300,
            warmup_stable_at: 0,
            flagged_unreliable: false,
            oom: false,
            synthetic: false,
            memory_source: "device".into(),
        }
    }

    pub fn report(results: Vec<BenchResult>) -> BenchReport {
        BenchReport {
            model_path: "model.onnx".into(),
            optimize_for: "latency".into(),
            results,
            skipped: vec![],
            recommendation: None,
            ran_at: jiff::Timestamp::UNIX_EPOCH,
        }
    }

    fn report_json(ran_at: &str) -> String {
        format!(
            r#"{{"model_path":"m","optimize_for":"latency","results":[],"skipped":[],
               "recommendation":null,"ran_at":"{ran_at}"}}"#
        )
    }

    #[test]
    fn baselines_saved_by_older_versions_still_load() {
        // `bench --save` files written while timestamps used chrono, in the
        // forms chrono emitted (Z suffix, microseconds or whole seconds).
        for ts in [
            "2026-10-21T04:42:36.182661Z",
            "2026-10-21T04:42:36Z",
            "2026-10-21T04:42:36.182661123Z",
            "2026-10-21T04:42:36+00:00",
        ] {
            let r: BenchReport =
                serde_json::from_str(&report_json(ts)).unwrap_or_else(|e| panic!("{ts}: {e}"));
            assert_eq!(
                r.ran_at.strftime("%Y-%m-%d %H:%M").to_string(),
                "2026-10-21 04:42"
            );
        }
    }

    #[test]
    fn timestamps_serialize_as_rfc3339_utc() {
        let r: BenchReport = serde_json::from_str(&report_json("2026-10-21T04:42:36.5Z")).unwrap();
        let v = serde_json::to_value(&r).unwrap();
        let s = v["ran_at"].as_str().unwrap();
        assert!(
            s.starts_with("2026-10-21T04:42:36.5") && s.ends_with('Z'),
            "{s}"
        );
        let now = serde_json::to_value(jiff::Timestamp::now()).unwrap();
        let now = now.as_str().unwrap();
        assert!(
            now.ends_with('Z') && now.contains('T') && now.len() >= 20,
            "{now}"
        );
    }
}
