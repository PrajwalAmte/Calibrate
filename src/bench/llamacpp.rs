//! llama.cpp, measured by its own `llama-bench`: the time to process a prompt
//! of `--seq-len` tokens, with the batch size as llama.cpp's `-b`.

use std::path::Path;
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use super::runtime::{Measurement, Settings};

/// One line of `llama-bench -o jsonl`.
#[derive(Deserialize)]
struct Test {
    n_prompt: u32,
    /// Nanoseconds per repetition.
    #[serde(default)]
    samples_ns: Vec<f64>,
    avg_ns: Option<f64>,
}

pub fn measure(model: &Path, batch_size: u32, settings: &Settings) -> Result<Measurement> {
    let mut command = Command::new("llama-bench");
    command
        .arg("-m")
        .arg(model)
        .args(["-p", &settings.seq_len.to_string()])
        .args(["-n", "0"])
        .args(["-b", &batch_size.to_string()])
        .args(["-r", &settings.iterations.to_string()])
        .args(["-o", "jsonl"]);
    let output = crate::util::output_with_timeout(&mut command, settings.timeout)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "llama-bench stopped with {}: {}",
            output.status,
            stderr.lines().last().unwrap_or_default()
        );
    }
    parse(&String::from_utf8_lossy(&output.stdout))
}

fn parse(stdout: &str) -> Result<Measurement> {
    let test = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Test>(line).ok())
        .find(|test| test.n_prompt > 0)
        .context("llama-bench reported no prompt-processing result")?;
    let samples = if test.samples_ns.is_empty() {
        Vec::from_iter(test.avg_ns)
    } else {
        test.samples_ns
    };
    if samples.is_empty() {
        bail!("llama-bench reported no timings");
    }
    let mean_ns = samples.iter().sum::<f64>() / samples.len() as f64;
    Ok(Measurement {
        latencies_us: samples.iter().map(|ns| (ns / 1e3) as u64).collect(),
        throughput_rps: 1e9 / mean_ns.max(1.0),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_repetition_is_a_sample() {
        let m = parse(
            r#"{"build_commit":"abc","n_prompt":512,"n_gen":0,"avg_ns":2000000,"samples_ns":[1900000,2000000,2100000]}"#,
        )
        .unwrap();
        assert_eq!(m.latencies_us, [1900, 2000, 2100]);
        assert_eq!(m.throughput_rps, 500.0);
    }

    #[test]
    fn older_versions_report_only_the_average() {
        let m = parse(
            "{\"n_prompt\":0,\"n_gen\":128,\"avg_ns\":5}\n{\"n_prompt\":64,\"n_gen\":0,\"avg_ns\":1000000}\n",
        )
        .unwrap();
        assert_eq!(m.latencies_us, [1000]);
        assert_eq!(m.throughput_rps, 1000.0);
    }

    #[test]
    fn other_output_is_an_error() {
        assert!(parse("| model | size |\n").is_err());
        assert!(parse(r#"{"n_prompt":64}"#).is_err());
    }
}
