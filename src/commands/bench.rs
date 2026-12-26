use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::bench::harness::{benchmark, warn_if_busy};
use crate::bench::runtime::{select, Settings, RUNTIMES};
use crate::bench::{compare, BenchReport, BenchResult, ModelFormat, Recommendation};
use crate::cli::{BenchArgs, BenchOutputFormat, OptimizeFor};
use crate::output::bench as output;

pub async fn run(args: BenchArgs) -> Result<()> {
    if !args.model.exists() {
        bail!("model file not found: {}", args.model.display());
    }
    let format = ModelFormat::detect(&args.model).with_context(|| {
        format!(
            "unknown model format: {} (expected .onnx, .gguf, .pt, .pth, .safetensors \
             or a directory with config.json)",
            args.model.display()
        )
    })?;
    // Read first, so that a wrong path does not cost a whole benchmark.
    let baseline: Option<BenchReport> = match &args.compare {
        Some(path) => {
            let read = || anyhow::Ok(serde_json::from_slice(&std::fs::read(path)?)?);
            Some(read().with_context(|| format!("cannot read baseline {}", path.display()))?)
        }
        None => None,
    };

    let (runtimes, mut skipped) = select(args.runtimes.as_deref(), format)?;
    if runtimes.is_empty() {
        eprintln!("No installed runtime can run {} models.", format.name());
        for runtime in &skipped {
            eprintln!("  {}: {}", runtime.name, runtime.reason);
        }
        let usable: Vec<_> = RUNTIMES
            .iter()
            .filter(|runtime| (runtime.supports)(format) && !runtime.synthetic)
            .map(|runtime| runtime.name)
            .collect();
        if usable.is_empty() {
            eprintln!("A .safetensors file needs the model's config.json next to it.");
        } else {
            eprintln!("Install one of: {}", usable.join(", "));
        }
        return Ok(());
    }

    let nvml = nvml_wrapper::Nvml::init().ok();
    let gpu = nvml.as_ref().and_then(|nvml| nvml.device_by_index(0).ok());
    match &gpu {
        Some(gpu) => warn_if_busy(gpu),
        None => eprintln!("No NVIDIA GPU found; runtimes use the Apple GPU or the CPU."),
    }

    let settings = Settings {
        warmup: args.warmup,
        iterations: args.iterations,
        throughput_window: Duration::from_secs_f64(args.throughput_window),
        timeout: Duration::from_secs_f64(args.timeout),
        seq_len: args.seq_len,
        input_shape: args.input_shape,
    };
    // One at a time: runtimes that share the GPU would slow each other down.
    let mut results = Vec::new();
    for runtime in runtimes {
        eprintln!("Benchmarking {}...", runtime.name);
        let (measured, failed) = benchmark(
            runtime,
            &args.model,
            &args.batch_sizes,
            &settings,
            gpu.as_ref(),
        );
        results.extend(measured);
        skipped.extend(failed);
    }

    let report = BenchReport {
        model_path: args.model.display().to_string(),
        optimize_for: format!("{:?}", args.optimize_for).to_lowercase(),
        recommendation: recommend(&results, args.optimize_for),
        results,
        skipped,
        ran_at: jiff::Timestamp::now(),
    };
    if let Some(path) = &args.save {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        eprintln!("Results saved to {}", path.display());
    }
    if let Some(baseline) = &baseline {
        print!("{}", compare::render(baseline, &report));
        return Ok(());
    }
    match args.output {
        BenchOutputFormat::Terminal => print!("{}", output::terminal(&report)),
        BenchOutputFormat::Json => println!("{}", serde_json::to_string_pretty(&report)?),
        BenchOutputFormat::Markdown => print!("{}", output::markdown(&report)),
    }
    Ok(())
}

/// The best real result that did not run out of memory.
fn recommend(results: &[BenchResult], optimize_for: OptimizeFor) -> Option<Recommendation> {
    let valid = results
        .iter()
        .filter(|r| !r.oom && !r.synthetic && r.stats.sample_count > 0);
    let (best, why) = match optimize_for {
        OptimizeFor::Latency => {
            let best = valid.min_by(|a, b| a.stats.p99_ms.total_cmp(&b.stats.p99_ms))?;
            let why = format!(
                "achieves the lowest p99 latency ({:.1}ms)",
                best.stats.p99_ms
            );
            (best, why)
        }
        OptimizeFor::Throughput => {
            let rate = |r: &BenchResult| r.stats.throughput_rps;
            let best = valid.max_by(|a, b| rate(a).total_cmp(&rate(b)))?;
            let why = format!("achieves the highest throughput ({:.0} req/s)", rate(best));
            (best, why)
        }
        OptimizeFor::Memory => {
            let best = valid
                .filter(|r| r.peak_memory_mib > 0.0)
                .min_by(|a, b| a.peak_memory_mib.total_cmp(&b.peak_memory_mib))?;
            let why = format!(
                "uses the least memory ({:.0} MiB peak)",
                best.peak_memory_mib
            );
            (best, why)
        }
    };
    Some(Recommendation {
        runtime: best.runtime.clone(),
        batch_size: best.batch_size,
        rationale: format!("{} at batch={} {why}.", best.runtime, best.batch_size),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::tests::result;

    #[test]
    fn each_goal_picks_its_own_winner() {
        let mut fast = result("fast", 1, 10.0);
        fast.peak_memory_mib = 900.0;
        let mut busy = result("busy", 8, 30.0);
        busy.stats.throughput_rps = 120.0;
        let mut small = result("small", 1, 20.0);
        small.peak_memory_mib = 200.0;
        let mut unknown_memory = result("unknown", 1, 25.0);
        unknown_memory.peak_memory_mib = 0.0;
        let results = [fast, busy, small, unknown_memory];

        for (goal, runtime, rationale) in [
            (
                OptimizeFor::Latency,
                "fast",
                "fast at batch=1 achieves the lowest p99 latency (10.0ms).",
            ),
            (
                OptimizeFor::Throughput,
                "busy",
                "busy at batch=8 achieves the highest throughput (120 req/s).",
            ),
            (
                OptimizeFor::Memory,
                "small",
                "small at batch=1 uses the least memory (200 MiB peak).",
            ),
        ] {
            let best = recommend(&results, goal).unwrap();
            assert_eq!(best.runtime, runtime);
            assert_eq!(best.rationale, rationale);
        }
    }

    #[test]
    fn failed_and_synthetic_results_are_never_recommended() {
        let mut oom = result("oom", 1, 1.0);
        oom.oom = true;
        let mut synthetic = result("synthetic", 1, 1.0);
        synthetic.synthetic = true;
        let mut results = vec![oom, synthetic];
        assert!(recommend(&results, OptimizeFor::Latency).is_none());
        results.push(result("real", 1, 50.0));
        let best = recommend(&results, OptimizeFor::Latency).unwrap();
        assert_eq!(best.runtime, "real");
    }
}
