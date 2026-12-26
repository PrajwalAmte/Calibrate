use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Result};
use serde::Deserialize;

use super::python::{measure, module_available};
use super::{llamacpp, ModelFormat, SkippedRuntime};

/// How to measure one model at one batch size.
pub struct Settings {
    pub warmup: u32,
    pub iterations: u32,
    pub throughput_window: Duration,
    /// Hard limit for one (runtime, batch size) pair.
    pub timeout: Duration,
    /// Sequence length for token-input models.
    pub seq_len: u32,
    /// Input dimensions after the batch dimension; `None` = infer.
    pub input_shape: Option<Vec<u32>>,
}

/// What a runtime measured.
#[derive(Debug, Default, Deserialize)]
pub struct Measurement {
    pub load_ms: u64,
    /// Time per batch, one entry per iteration.
    pub latencies_us: Vec<u64>,
    /// Batches per second over the throughput window.
    pub throughput_rps: f64,
    /// Peak resident memory of the runtime's process.
    pub host_mib: Option<f64>,
    /// Peak memory of the runtime's GPU allocator.
    pub device_mib: Option<f64>,
}

/// An inference runtime that `bench` can measure.
pub struct Runtime {
    pub name: &'static str,
    pub installed: fn() -> bool,
    pub supports: fn(ModelFormat) -> bool,
    pub measure: fn(&Path, u32, &Settings) -> Result<Measurement>,
    /// A microbenchmark that does not run the model: only runs when named with
    /// `--runtimes`, is labelled in the results and is never recommended.
    pub synthetic: bool,
}

/// Every runtime, in display order.
pub const RUNTIMES: &[Runtime] = &[
    Runtime {
        name: "transformers",
        installed: || module_available("transformers"),
        supports: |format| format == ModelFormat::HuggingFace,
        measure: |model, batch, settings| {
            let driver = include_str!("drivers/transformers.py");
            measure(driver, model, batch, settings)
        },
        synthetic: false,
    },
    Runtime {
        name: "torchscript",
        installed: || module_available("torch"),
        supports: |format| format == ModelFormat::TorchScript,
        measure: |model, batch, settings| {
            let driver = include_str!("drivers/torchscript.py");
            measure(driver, model, batch, settings)
        },
        synthetic: false,
    },
    Runtime {
        name: "onnxruntime",
        installed: || module_available("onnxruntime"),
        supports: |format| format == ModelFormat::Onnx,
        measure: |model, batch, settings| {
            let driver = include_str!("drivers/onnxruntime.py");
            measure(driver, model, batch, settings)
        },
        synthetic: false,
    },
    Runtime {
        name: "tensorrt",
        installed: || module_available("tensorrt") && module_available("pycuda"),
        supports: |format| format == ModelFormat::Onnx,
        measure: |model, batch, settings| {
            let driver = include_str!("drivers/tensorrt.py");
            measure(driver, model, batch, settings)
        },
        synthetic: false,
    },
    Runtime {
        name: "llamacpp",
        installed: || crate::util::which("llama-bench").is_some(),
        supports: |format| format == ModelFormat::Gguf,
        measure: llamacpp::measure,
        synthetic: false,
    },
    #[cfg(target_os = "macos")]
    Runtime {
        name: "metal-gemv",
        installed: || metal::Device::system_default().is_some(),
        supports: |format| matches!(format, ModelFormat::SafeTensors | ModelFormat::HuggingFace),
        measure: super::metal::measure,
        synthetic: true,
    },
];

/// The runtimes to benchmark, and those that cannot run with the reason why.
///
/// `requested` holds the names from `--runtimes`; without it, every runtime for
/// the model's format is used.
pub fn select(
    requested: Option<&[String]>,
    format: ModelFormat,
) -> Result<(Vec<&'static Runtime>, Vec<SkippedRuntime>)> {
    let is = |runtime: &Runtime, name: &String| runtime.name.eq_ignore_ascii_case(name);
    for name in requested.unwrap_or_default() {
        if !RUNTIMES.iter().any(|runtime| is(runtime, name)) {
            let known: Vec<_> = RUNTIMES.iter().map(|runtime| runtime.name).collect();
            bail!("unknown runtime '{name}' (available: {})", known.join(", "));
        }
    }
    let (mut selected, mut skipped) = (Vec::new(), Vec::new());
    for runtime in RUNTIMES {
        let supported = (runtime.supports)(format);
        let wanted = match requested {
            Some(names) => names.iter().any(|name| is(runtime, name)),
            None => supported && !runtime.synthetic,
        };
        if !wanted {
            continue;
        }
        let reason = if !supported {
            format!("cannot run {} models", format.name())
        } else if !(runtime.installed)() {
            "not installed".into()
        } else {
            selected.push(runtime);
            continue;
        };
        skipped.push(SkippedRuntime {
            name: runtime.name.into(),
            reason,
        });
    }
    Ok((selected, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_runtimes_for_another_format_are_skipped_with_a_reason() {
        let names = ["LlamaCpp".to_string()];
        let (selected, skipped) = select(Some(&names), ModelFormat::Onnx).unwrap();
        assert!(selected.is_empty());
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].name, "llamacpp");
        assert_eq!(skipped[0].reason, "cannot run ONNX models");
    }

    #[test]
    fn synthetic_runtimes_run_only_when_named() {
        let (selected, skipped) = select(None, ModelFormat::SafeTensors).unwrap();
        assert!(selected.is_empty() && skipped.is_empty());
    }
}
