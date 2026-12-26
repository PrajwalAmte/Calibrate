use crate::bench::{BenchReport, BenchResult};

/// The cells of one result, the same in every format.
struct Row {
    name: String,
    /// p50, p99, throughput and memory.
    cells: [String; 4],
    recommended: bool,
}

impl Row {
    fn new(report: &BenchReport, result: &BenchResult) -> Self {
        let stats = &result.stats;
        let memory = match (result.memory_source.as_str(), result.peak_memory_mib) {
            ("none" | "", mib) if mib <= 0.0 => "n/a".into(),
            ("host_rss", mib) => format!("{mib:.0} MiB (host)"),
            (_, mib) => format!("{mib:.0} MiB"),
        };
        Self {
            name: if result.synthetic {
                format!("{} (synthetic)", result.runtime)
            } else {
                result.runtime.clone()
            },
            cells: if result.oom {
                std::array::from_fn(|_| "OOM".into())
            } else {
                [
                    format!("{:.1}ms", stats.p50_ms),
                    format!("{:.1}ms", stats.p99_ms),
                    format!("{:.0} req/s", stats.throughput_rps),
                    memory,
                ]
            },
            recommended: report.recommendation.as_ref().is_some_and(|best| {
                best.runtime == result.runtime && best.batch_size == result.batch_size
            }),
        }
    }
}

/// A table for the terminal. `>` marks the recommended row, `*` an unreliable
/// one and `!` one that ran out of memory.
pub fn terminal(report: &BenchReport) -> String {
    let results = &report.results;
    let mut out = String::new();
    if results.is_empty() {
        out += "No benchmark results to display.\n";
    } else {
        let rows: Vec<Row> = results.iter().map(|r| Row::new(report, r)).collect();
        let width = rows.iter().map(|r| r.name.len()).max().unwrap_or(0).max(7);
        out += &format!(
            "\n  {:<width$}  {:>5}  {:>9}  {:>9}  {:>12}  {:>10}\n",
            "Runtime", "Batch", "p50", "p99", "Throughput", "Memory"
        );
        out += &format!(
            "  {:-<width$}  {:-<5}  {:-<9}  {:-<9}  {:-<12}  {:-<10}\n",
            "", "", "", "", "", ""
        );
        for (row, result) in rows.iter().zip(results) {
            let [p50, p99, throughput, memory] = &row.cells;
            let best = if row.recommended { '>' } else { ' ' };
            let flag = match result {
                r if r.flagged_unreliable => '*',
                r if r.oom => '!',
                _ => ' ',
            };
            out += &format!(
                "{best}{flag} {:<width$}  {:>5}  {p50:>9}  {p99:>9}  {throughput:>12}  {memory:>10}\n",
                row.name, result.batch_size
            );
        }
        out += "\n";
        let mut note = |applies: fn(&BenchResult) -> bool, text: &str| {
            if results.iter().any(applies) {
                out += &format!("  {text}\n");
            }
        };
        note(
            |r| r.synthetic,
            "(synthetic) kernel microbenchmark — does not run the model; never recommended.",
        );
        note(
            |r| r.memory_source == "host_rss",
            "Memory marked (host) is the runtime process's peak RSS (CPU inference).",
        );
        note(
            |r| r.flagged_unreliable,
            "* High variance detected — results may be unreliable.\n    \
             Stop other processes and re-run for accurate measurements.\n",
        );
    }
    if let Some(best) = &report.recommendation {
        out += &format!(
            "Recommendation (optimising for {}): {} at batch={}\n  {}\n\n",
            report.optimize_for, best.runtime, best.batch_size, best.rationale
        );
    }
    if !report.skipped.is_empty() {
        out += "Skipped runtimes:\n";
        for skipped in &report.skipped {
            out += &format!("  {}: {}\n", skipped.name, skipped.reason);
        }
        out += "\n";
    }
    out
}

/// A Markdown document.
pub fn markdown(report: &BenchReport) -> String {
    let mut out = format!(
        "# calibrate bench report\n\n**Model:** `{}`  \n**Optimising for:** {}  \n**Ran at:** {}  \n\n",
        report.model_path,
        report.optimize_for,
        report.ran_at.strftime("%Y-%m-%d %H:%M UTC")
    );
    if !report.results.is_empty() {
        out += "## Results\n\n\
                | Runtime | Batch | p50 | p99 | Throughput | Memory |\n\
                |---------|------:|----:|----:|-----------:|-------:|\n";
        for result in &report.results {
            let row = Row::new(report, result);
            let name = if row.recommended {
                format!("**{}** ✓", row.name)
            } else {
                row.name
            };
            let flag = if result.flagged_unreliable { " *" } else { "" };
            out += &format!(
                "| {name}{flag} | {} | {} |\n",
                result.batch_size,
                row.cells.join(" | ")
            );
        }
        out += "\n";
        if report.results.iter().any(|r| r.flagged_unreliable) {
            out += "> \\* High variance detected. \
                    Stop other processes and re-run for reliable results.\n\n";
        }
    }
    if let Some(best) = &report.recommendation {
        out += &format!(
            "## Recommendation\n\n**{} at batch={}** — {}\n\n",
            best.runtime, best.batch_size, best.rationale
        );
    }
    if !report.skipped.is_empty() {
        out += "## Skipped runtimes\n\n";
        for skipped in &report.skipped {
            out += &format!("- **{}**: {}\n", skipped.name, skipped.reason);
        }
        out += "\n";
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::tests::{report, result};
    use crate::bench::Recommendation;

    #[test]
    fn both_formats_show_the_best_the_noisy_and_the_failed_run() {
        let mut best = result("onnxruntime", 1, 10.0);
        best.flagged_unreliable = true;
        let mut oom = result("onnxruntime", 8, 10.0);
        oom.oom = true;
        let mut host = result("tensorrt", 1, 20.0);
        host.memory_source = "host_rss".into();
        let mut report = report(vec![best, oom, host]);
        report.recommendation = Some(Recommendation {
            runtime: "onnxruntime".into(),
            batch_size: 1,
            rationale: "It is the fastest.".into(),
        });

        let text = terminal(&report);
        for row in [
            ">* onnxruntime      1     10.0ms     10.0ms      50 req/s     512 MiB\n",
            " ! onnxruntime      8        OOM        OOM           OOM         OOM\n",
            "   tensorrt         1     20.0ms     20.0ms      50 req/s  512 MiB (host)\n",
        ] {
            assert!(text.contains(row), "{row}{text}");
        }
        let text = markdown(&report);
        for row in [
            "| **onnxruntime** ✓ * | 1 | 10.0ms | 10.0ms | 50 req/s | 512 MiB |\n",
            "| onnxruntime | 8 | OOM | OOM | OOM | OOM |\n",
            "| tensorrt | 1 | 20.0ms | 20.0ms | 50 req/s | 512 MiB (host) |\n",
        ] {
            assert!(text.contains(row), "{row}{text}");
        }
    }
}
