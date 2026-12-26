//! Runtimes that are measured in a Python process of their own, so interpreter
//! start-up is never timed and memory belongs to the model alone.
//!
//! The scripts are in `drivers/`; `common.py` describes what they have to do.

use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Result};

use super::runtime::{Measurement, Settings};
use crate::util::output_with_timeout;

/// The Python interpreter: `$CALIBRATE_PYTHON` or `python3`.
fn python() -> Command {
    Command::new(std::env::var("CALIBRATE_PYTHON").unwrap_or_else(|_| "python3".into()))
}

/// Whether `import <module>` works.
pub fn module_available(module: &str) -> bool {
    output_with_timeout(
        python().args(["-c", &format!("import {module}")]),
        Duration::from_secs(60),
    )
    .is_ok_and(|output| output.status.success())
}

/// Run a driver script and return what it measured.
pub fn measure(
    driver: &str,
    model: &Path,
    batch_size: u32,
    settings: &Settings,
) -> Result<Measurement> {
    let mut script = tempfile::Builder::new()
        .prefix("calibrate_bench_")
        .suffix(".py")
        .tempfile()?;
    write!(script, "{}\n{driver}", include_str!("drivers/common.py"))?;
    let input_shape: Vec<String> = settings
        .input_shape
        .iter()
        .flatten()
        .map(u32::to_string)
        .collect();
    let mut command = python();
    command.arg(script.path()).arg(model).args([
        batch_size.to_string(),
        settings.warmup.to_string(),
        settings.iterations.to_string(),
        settings.seq_len.to_string(),
        settings.throughput_window.as_secs_f64().to_string(),
        input_shape.join(","),
    ]);
    let output = output_with_timeout(&mut command, settings.timeout)?;

    // Libraries print to stdout too: the result is the last line that parses.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let result = stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<Result<Measurement, String>>(line).ok());
    match result {
        Some(Ok(measurement)) => Ok(measurement),
        Some(Err(message)) => bail!(message),
        None => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let lines: Vec<&str> = stderr.lines().collect();
            let tail = &lines[lines.len().saturating_sub(5)..];
            bail!(
                "Python stopped with {}: {}",
                output.status,
                tail.join(" | ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `driver` with three batches of `[3, 4, 8]`; `None` without Python.
    fn run(driver: &str, timeout: f64) -> Option<Result<Measurement>> {
        let settings = Settings {
            warmup: 1,
            iterations: 7,
            throughput_window: Duration::from_millis(20),
            timeout: Duration::from_secs_f64(timeout),
            seq_len: 5,
            input_shape: Some(vec![4, 8]),
        };
        module_available("json").then(|| measure(driver, Path::new("model"), 3, &settings))
    }

    #[test]
    fn a_driver_gets_the_settings_and_reports_a_measurement() {
        let driver = r#"
def prepare(model):
    assert (model, BATCH_SIZE, SEQ_LEN, INPUT_SHAPE) == ("model", 3, 5, [4, 8])
    print("{noise}")
    return lambda: time.sleep(0.001)
bench(lambda: MODEL, prepare)
"#;
        let Some(result) = run(driver, 60.0) else {
            return;
        };
        let m = result.unwrap();
        assert_eq!(m.latencies_us.len(), 7, "--iterations is honoured");
        assert!(m.latencies_us.iter().all(|&us| us >= 1000));
        assert!(m.throughput_rps > 0.0 && m.throughput_rps <= 1000.0);
        assert!(m.host_mib.unwrap() > 1.0);
        assert_eq!(m.device_mib, None);
    }

    #[test]
    fn a_failing_driver_reports_its_exception() {
        if let Some(result) = run("raise RuntimeError('CUDA out of memory')", 60.0) {
            let error = result.unwrap_err().to_string();
            assert_eq!(error, "RuntimeError: CUDA out of memory");
        }
    }

    #[test]
    fn a_crashed_driver_reports_its_last_words() {
        let driver = "import os; sys.stderr.write('bus error\\n'); sys.stderr.flush(); os._exit(3)";
        if let Some(result) = run(driver, 60.0) {
            let error = result.unwrap_err().to_string();
            assert!(error.ends_with("exit status: 3: bus error"), "{error}");
        }
    }

    #[test]
    fn a_hung_driver_is_killed() {
        if let Some(result) = run("time.sleep(60)", 0.8) {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("timed out"), "{error}");
        }
    }
}
