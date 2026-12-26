use super::{BenchReport, BenchResult};

/// A p99 latency change of more than this is a regression or an improvement.
const THRESHOLD_PCT: f64 = 5.0;

/// A side-by-side comparison of two benchmark reports.
pub fn render(baseline: &BenchReport, current: &BenchReport) -> String {
    let label = |r: &BenchResult| format!("{} ({})", r.runtime, r.batch_size);
    let origin = |r: &BenchReport| format!("{} ({})", r.model_path, r.ran_at.strftime("%Y-%m-%d"));
    let header = format!(
        "{:<20} {:>6}  {:>9} {:>9} {:>9}  {:>12}  {:>11}",
        "Runtime (batch)", "Change", "Δ p50", "Δ p99", "Δ tput", "Δ memory", "Status"
    );
    let mut lines = vec![
        "Benchmark comparison".to_string(),
        format!("  Baseline : {}", origin(baseline)),
        format!("  Current  : {}\n", origin(current)),
        format!("{header}\n{}", "-".repeat(header.len())),
    ];
    for now in &current.results {
        let Some(base) = find(baseline, now) else {
            lines.push(format!("{:<20} {:>6}", label(now), "NEW"));
            continue;
        };
        lines.push(format!(
            "{:<20} {:>6}  {:>+8.1}ms {:>+8.1}ms {:>+8.1}/s  {:>+10.0}MiB  {:>11}",
            label(now),
            if now.oom { "OOM" } else { "" },
            now.stats.p50_ms - base.stats.p50_ms,
            now.stats.p99_ms - base.stats.p99_ms,
            now.stats.throughput_rps - base.stats.throughput_rps,
            now.peak_memory_mib - base.peak_memory_mib,
            status(base, now),
        ));
    }
    for base in &baseline.results {
        if find(current, base).is_none() {
            lines.push(format!("{:<20} {:>6}", label(base), "REMOVED"));
        }
    }
    lines.join("\n") + "\n"
}

fn find<'a>(report: &'a BenchReport, wanted: &BenchResult) -> Option<&'a BenchResult> {
    report
        .results
        .iter()
        .find(|r| r.runtime == wanted.runtime && r.batch_size == wanted.batch_size)
}

fn status(base: &BenchResult, now: &BenchResult) -> &'static str {
    // A run that ran out of memory has no latency to compare.
    let change_pct = match (base.oom, now.oom) {
        (false, true) => f64::INFINITY,
        (true, false) => f64::NEG_INFINITY,
        _ => (now.stats.p99_ms / base.stats.p99_ms - 1.0) * 100.0,
    };
    if change_pct > THRESHOLD_PCT {
        "REGRESSION"
    } else if change_pct < -THRESHOLD_PCT {
        "improvement"
    } else {
        "unchanged"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::tests::{report, result};

    #[test]
    fn results_are_matched_by_runtime_and_batch() {
        let base = report(vec![
            result("slower", 1, 10.0),
            result("faster", 1, 10.0),
            result("same", 1, 10.0),
            result("gone", 1, 10.0),
        ]);
        let now = report(vec![
            result("slower", 1, 11.0),
            result("faster", 1, 8.0),
            result("same", 1, 10.3),
            result("same", 8, 10.0),
        ]);
        let text = render(&base, &now);
        let line = |label: &str| text.lines().find(|l| l.starts_with(label)).unwrap();
        assert!(line("slower (1)").ends_with("REGRESSION"), "{text}");
        assert!(line("faster (1)").ends_with("improvement"), "{text}");
        assert!(line("same (1)").ends_with("unchanged"), "{text}");
        assert!(line("same (8)").ends_with("NEW"), "{text}");
        assert!(line("gone (1)").ends_with("REMOVED"), "{text}");
    }

    #[test]
    fn running_out_of_memory_is_a_regression() {
        let fine = result("r", 1, 10.0);
        let oom = BenchResult {
            oom: true,
            ..result("r", 1, 0.0)
        };
        assert_eq!(status(&fine, &oom), "REGRESSION");
        assert_eq!(status(&oom, &fine), "improvement");
        assert_eq!(status(&oom, &oom), "unchanged");
    }
}
