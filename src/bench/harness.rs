use std::path::Path;
use std::time::{Duration, Instant};

use nvml_wrapper::Device;

use super::runtime::{Measurement, Runtime, Settings};
use super::{BenchResult, BenchStats, SkippedRuntime};

/// Measure one runtime at each batch size.
///
/// A batch size that runs out of memory is a result; one that fails in any
/// other way is returned as skipped, with the reason.
pub fn benchmark(
    runtime: &Runtime,
    model: &Path,
    batch_sizes: &[u32],
    settings: &Settings,
    gpu: Option<&Device>,
) -> (Vec<BenchResult>, Vec<SkippedRuntime>) {
    let (mut results, mut skipped) = (Vec::new(), Vec::new());
    for &batch_size in batch_sizes {
        let (measured, oom) = match (runtime.measure)(model, batch_size, settings) {
            Ok(measured) => (measured, false),
            Err(e) if is_out_of_memory(&e) => (Measurement::default(), true),
            Err(e) => {
                skipped.push(SkippedRuntime {
                    name: format!("{} (batch={batch_size})", runtime.name),
                    reason: format!("{e:#}"),
                });
                continue;
            }
        };
        let (memory_mib, memory_source) = match (measured.device_mib, measured.host_mib) {
            (Some(device), _) => (device, "device"),
            (None, Some(host)) => (host, "host_rss"),
            (None, None) => (0.0, "none"),
        };
        let stats = BenchStats::new(measured.latencies_us, measured.throughput_rps);
        results.push(BenchResult {
            runtime: runtime.name.into(),
            batch_size,
            flagged_unreliable: stats.cv > 0.20,
            stats,
            peak_memory_mib: memory_mib,
            memory_delta_mib: memory_mib,
            load_time_ms: measured.load_ms,
            warmup_stable_at: 0,
            oom,
            synthetic: runtime.synthetic,
            memory_source: memory_source.into(),
        });
        if let Some(gpu) = gpu {
            wait_until_idle(gpu, Duration::from_secs(30));
        }
    }
    (results, skipped)
}

fn is_out_of_memory(error: &anyhow::Error) -> bool {
    let message = format!("{error:#}").to_lowercase();
    [
        "out of memory",
        "cuda_error_out_of_memory",
        "cudaerrormemoryallocation",
        "failed to allocate",
    ]
    .iter()
    .any(|text| message.contains(text))
        || message
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| word == "oom")
}

/// Warn when other processes would disturb the measurements.
pub fn warn_if_busy(gpu: &Device) {
    let others = gpu.running_compute_processes().map_or(0, |p| p.len());
    if others > 0 {
        eprintln!(
            "Warning: {others} other process(es) are using the GPU, which makes these results \
             unreliable. Stop them and run again."
        );
    }
}

/// Let the GPU settle (5% utilization or less) before the next measurement.
fn wait_until_idle(gpu: &Device, timeout: Duration) {
    let start = Instant::now();
    while gpu.utilization_rates().map_or(true, |u| u.gpu > 5) {
        if start.elapsed() >= timeout {
            eprintln!(
                "Warning: the GPU is still busy after {}s; continuing anyway.",
                timeout.as_secs()
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime(measure: fn(&Path, u32, &Settings) -> anyhow::Result<Measurement>) -> Runtime {
        Runtime {
            name: "fake",
            installed: || true,
            supports: |_| true,
            measure,
            synthetic: false,
        }
    }

    fn run(runtime: &Runtime) -> (Vec<BenchResult>, Vec<SkippedRuntime>) {
        let settings = Settings {
            warmup: 0,
            iterations: 2,
            throughput_window: Duration::ZERO,
            timeout: Duration::ZERO,
            seq_len: 1,
            input_shape: None,
        };
        benchmark(runtime, Path::new("model"), &[1, 8, 32], &settings, None)
    }

    #[test]
    fn oom_is_a_result_and_other_errors_are_skipped() {
        let (results, skipped) = run(&runtime(|_, batch, _| match batch {
            1 => Ok(Measurement {
                latencies_us: vec![1000, 9000],
                host_mib: Some(300.0),
                device_mib: Some(200.0),
                ..Default::default()
            }),
            8 => Err(anyhow::anyhow!("CUDA out of memory").context("driver")),
            _ => Err(anyhow::anyhow!("killed").context("driver")),
        }));
        assert_eq!(results.len(), 2);
        assert!(!results[0].oom && results[0].flagged_unreliable);
        assert_eq!(results[0].peak_memory_mib, 200.0);
        assert_eq!(results[0].memory_source, "device");
        assert!(results[1].oom && results[1].stats.sample_count == 0);
        assert_eq!(results[1].memory_source, "none");
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].name, "fake (batch=32)");
        assert_eq!(skipped[0].reason, "driver: killed");
    }

    #[test]
    fn out_of_memory_errors_are_recognised() {
        let is_oom = |message: &str| is_out_of_memory(&anyhow::anyhow!("{message}"));
        assert!(is_oom("CUDA error: out of memory"));
        assert!(is_oom("RuntimeError: CUDA (OOM)"));
        assert!(!is_oom("model file not found"));
        assert!(!is_oom("CUDA error: device-side assert triggered"));
        assert!(!is_oom("no room in the zoom config"));
    }
}
