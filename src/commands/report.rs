//! `calibrate report` and `calibrate compare`.

use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::cli::{CompareArgs, CompareOutput, ReportArgs};
use crate::report::{self, compare, html, TraceOptions};

/// `compare` exits with this when the current run is slower than allowed.
pub const EXIT_REGRESSION: i32 = 3;

/// Summarise `input` and write it to `output` as a self-contained page.
pub fn write_html(input: &Path, output: &Path, title: &str, options: TraceOptions) -> Result<()> {
    let summary = report::load(input, options)?;
    std::fs::write(output, html::render(&summary, title)?)
        .with_context(|| format!("writing {}", output.display()))
}

pub async fn run_report(args: ReportArgs) -> Result<()> {
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| args.input.with_extension("html"));
    if output == args.input {
        bail!("the report would overwrite its input; choose another --output");
    }
    let title = args.title.clone().unwrap_or_else(|| {
        let name = args.input.file_stem().unwrap_or_default();
        format!("calibrate report — {}", name.to_string_lossy())
    });
    let options = TraceOptions {
        cost_per_hour: args.cost_per_hour,
        target_mfu: args.target_mfu,
    };
    tokio::task::spawn_blocking({
        let output = output.clone();
        move || write_html(&args.input, &output, &title, options)
    })
    .await
    .context("report generation panicked")??;
    println!("{}", output.display());
    Ok(())
}

pub async fn run_compare(args: CompareArgs) -> Result<()> {
    let options = TraceOptions {
        cost_per_hour: args.cost_per_hour,
        target_mfu: None,
    };
    let (baseline, current) = (args.baseline.clone(), args.current.clone());
    let (a, b) = tokio::task::spawn_blocking(move || {
        anyhow::Ok((
            report::load(&baseline, options)?,
            report::load(&current, options)?,
        ))
    })
    .await
    .context("comparison panicked")??;
    let comparison = compare::compare(&a, &b);

    match args.output {
        CompareOutput::Terminal => print!("{}", compare::render_terminal(&comparison)),
        CompareOutput::Markdown => print!("{}", compare::render_markdown(&comparison)),
        CompareOutput::Json => println!("{}", serde_json::to_string_pretty(&comparison)?),
    }

    if let Some(limit) = args.fail_on_regression {
        // A gate that cannot measure must not pass.
        let Some(gate) = &comparison.gate else {
            if let Some(why) = &comparison.gate_skipped {
                bail!(
                    "--fail-on-regression cannot judge this comparison: {why}; record the \
                     baseline on the same GPU type and count"
                );
            }
            bail!(
                "--fail-on-regression needs throughput or comparable MFU in both runs; record \
                 them with `calibrate run`"
            );
        };
        if -gate.change_pct > limit {
            eprintln!(
                "[calibrate] regression: {} fell {:.1}% (limit {limit}%)",
                gate.metric, -gate.change_pct
            );
            std::process::exit(EXIT_REGRESSION);
        }
        eprintln!(
            "[calibrate] ok: {} changed {:+.1}% (limit -{limit}%)",
            gate.metric, gate.change_pct
        );
    }
    Ok(())
}
