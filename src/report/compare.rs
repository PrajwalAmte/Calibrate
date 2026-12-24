//! Two sessions side by side, and the pass/fail rule CI uses.

use serde::Serialize;

use super::Summary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Better {
    Higher,
    Lower,
    /// Context only: neither direction is good in itself.
    Neither,
}

#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub metric: &'static str,
    pub unit: &'static str,
    pub baseline: Option<f64>,
    pub current: Option<f64>,
    /// Relative change in percent; for metrics already in percent, the
    /// difference in points (`points` is true).
    pub change: Option<f64>,
    pub points: bool,
    /// "better", "worse", "same" or null when it cannot be judged.
    pub verdict: Option<&'static str>,
}

/// The figure that decides whether a change made training slower.
#[derive(Debug, Clone, Serialize)]
pub struct Gate {
    pub metric: &'static str,
    /// Relative change in percent; negative is slower.
    pub change_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub rows: Vec<Row>,
    pub gate: Option<Gate>,
    /// Why there is no gate even though both runs have a comparable figure.
    pub gate_skipped: Option<String>,
    pub notes: Vec<String>,
}

/// Changes smaller than this are reported as "same": GPU timings are noisy.
const NOISE_PCT: f64 = 2.0;
const COST_METRIC: &str = "Cost per 1M tokens";

fn row(
    metric: &'static str,
    unit: &'static str,
    better: Better,
    baseline: Option<f64>,
    current: Option<f64>,
) -> Row {
    let points = unit == "%";
    let change = match (baseline, current) {
        (Some(a), Some(b)) if points => Some(b - a),
        (Some(a), Some(b)) if a != 0.0 => Some((b - a) / a * 100.0),
        _ => None,
    };
    let verdict = change.and_then(|c| {
        let up = match better {
            Better::Higher => c > 0.0,
            Better::Lower => c < 0.0,
            Better::Neither => return None,
        };
        Some(if c.abs() < NOISE_PCT {
            "same"
        } else if up {
            "better"
        } else {
            "worse"
        })
    });
    Row {
        metric,
        unit,
        baseline,
        current,
        change,
        points,
        verdict,
    }
}

fn usd_per_million_tokens(s: &Summary) -> Option<f64> {
    let (cph, tps) = (s.cost_per_hour?, s.tokens_per_sec?);
    (tps > 0.0).then_some(cph / 3600.0 / tps * 1e6)
}

pub fn compare(a: &Summary, b: &Summary) -> Comparison {
    let mut notes = Vec::new();
    let same_hardware = a.gpu_name == b.gpu_name && a.gpu_count == b.gpu_count;
    if !same_hardware {
        notes.push(format!(
            "Different hardware: {} x{} vs {} x{}. Performance figures are shown but not judged.",
            a.gpu_name, a.gpu_count, b.gpu_name, b.gpu_count
        ));
    }
    let same_source = a.mfu_source == b.mfu_source;
    if !same_source {
        notes.push(format!(
            "MFU is not compared: one run has {} and the other {} figures.",
            a.mfu_source, b.mfu_source
        ));
    }
    if a.duration_secs.min(b.duration_secs) < 60.0 {
        notes.push("A run shorter than 60 s: expect noisy figures.".into());
    }
    let mfu = |s: &Summary| s.mfu_pct.filter(|_| same_source);
    let wait = |s: &Summary| {
        s.split
            .as_ref()
            .filter(|_| s.split_measured)
            .map(|x| x.data_wait_pct)
    };
    let rows: Vec<Row> = vec![
        row(
            "Samples/s",
            "/s",
            Better::Higher,
            a.samples_per_sec,
            b.samples_per_sec,
        ),
        row(
            "Tokens/s",
            "/s",
            Better::Higher,
            a.tokens_per_sec,
            b.tokens_per_sec,
        ),
        row("MFU", "%", Better::Higher, mfu(a), mfu(b)),
        row(
            "Step time (p50)",
            "ms",
            Better::Neither,
            a.step_ms,
            b.step_ms,
        ),
        row("Data wait", "%", Better::Lower, wait(a), wait(b)),
        row(
            "Time in steps",
            "%",
            Better::Higher,
            a.in_steps_pct,
            b.in_steps_pct,
        ),
        row(
            "Memory bandwidth",
            "%",
            Better::Neither,
            a.mem_bandwidth_pct,
            b.mem_bandwidth_pct,
        ),
        row(
            "GPU busy",
            "%",
            Better::Neither,
            a.gpu_busy_pct,
            b.gpu_busy_pct,
        ),
        row(
            "Peak GPU memory",
            "GiB",
            Better::Lower,
            a.peak_vram_gib,
            b.peak_vram_gib,
        ),
        row(
            COST_METRIC,
            "USD",
            Better::Lower,
            usd_per_million_tokens(a),
            usd_per_million_tokens(b),
        ),
    ]
    .into_iter()
    .filter(|r| r.baseline.is_some() || r.current.is_some())
    .map(|mut r| {
        // Another GPU changes every performance figure by itself. Cost per
        // token is the one that is meant to be compared across GPUs.
        if !same_hardware && r.metric != COST_METRIC {
            r.verdict = None;
        }
        r
    })
    .collect();

    // Samples/s first: padding cannot inflate it.
    let gate = ["Samples/s", "Tokens/s", "MFU"].iter().find_map(|name| {
        let r = rows.iter().find(|r| r.metric == *name)?;
        let (a, b) = (r.baseline?, r.current?);
        (a > 0.0).then_some(Gate {
            metric: r.metric,
            change_pct: (b - a) / a * 100.0,
        })
    });
    // Throughput on one GPU says nothing about a change measured on another:
    // a faster runner would hide a regression, a slower one would invent one.
    let (gate, gate_skipped) = match gate {
        Some(_) if !same_hardware => (
            None,
            Some(format!(
                "the runs used different hardware ({} x{} vs {} x{})",
                a.gpu_name, a.gpu_count, b.gpu_name, b.gpu_count
            )),
        ),
        g => (g, None),
    };
    Comparison {
        rows,
        gate,
        gate_skipped,
        notes,
    }
}

fn value(v: Option<f64>, unit: &str) -> String {
    let Some(v) = v else {
        return "n/a".into();
    };
    let digits = match v.abs() {
        x if x >= 100.0 => 0,
        x if x >= 1.0 => 1,
        _ => 3,
    };
    match unit {
        "%" => format!("{v:.1}%"),
        "USD" => format!("${v:.digits$}"),
        "/s" => format!("{v:.digits$}"),
        u => format!("{v:.digits$} {u}"),
    }
}

fn change(r: &Row) -> String {
    match r.change {
        None => String::new(),
        Some(c) if r.points => format!("{c:+.1} pts"),
        Some(c) => format!("{c:+.1}%"),
    }
}

pub fn render_terminal(c: &Comparison) -> String {
    let mut out = format!(
        "{:<20} {:>12} {:>12} {:>11}\n",
        "", "baseline", "current", "change"
    );
    for r in &c.rows {
        out.push_str(&format!(
            "{:<20} {:>12} {:>12} {:>11}  {}\n",
            r.metric,
            value(r.baseline, r.unit),
            value(r.current, r.unit),
            change(r),
            r.verdict.unwrap_or("")
        ));
    }
    for n in &c.notes {
        out.push_str(&format!("note: {n}\n"));
    }
    out
}

pub fn render_markdown(c: &Comparison) -> String {
    let mut out = String::from(
        "### calibrate: training performance\n\n\
         | Metric | Baseline | Current | Change | |\n|---|---:|---:|---:|---|\n",
    );
    for r in &c.rows {
        let mark = match r.verdict {
            Some("better") => "✅ better",
            Some("worse") => "❌ worse",
            Some(_) => "same",
            None => "",
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {mark} |\n",
            r.metric,
            value(r.baseline, r.unit),
            value(r.current, r.unit),
            change(r)
        ));
    }
    for n in &c.notes {
        // Notes quote GPU names from a file; keep them from forming Markdown.
        let plain = n.replace(['|', '<', '>', '[', ']', '`', '@'], " ");
        out.push_str(&format!("\n> {plain}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{Finding, Summary};
    use super::*;

    fn summary(source: &str, mfu: f64, tps: Option<f64>, sps: Option<f64>) -> Summary {
        Summary {
            calibrate_version: "x".into(),
            started_ms: 0,
            duration_secs: 120.0,
            gpu_name: "G".into(),
            gpu_count: 1,
            mfu_source: source.into(),
            mfu_upper_bound: false,
            mfu_pct: Some(mfu),
            tokens_per_sec: tps,
            samples_per_sec: sps,
            step_ms: Some(100.0),
            gpu_busy_pct: Some(90.0),
            mem_bandwidth_pct: None,
            in_steps_pct: None,
            checkpoint_pct: None,
            peak_vram_gib: Some(10.0),
            vram_total_gib: Some(24.0),
            split: None,
            split_measured: false,
            cost_per_hour: Some(3.6),
            spent_usd: None,
            wasted_usd: None,
            finding: Finding::default(),
            warnings: vec![],
            points: vec![],
        }
    }

    #[test]
    fn judges_direction_and_gates_on_samples_first() {
        let a = summary("instrumented", 30.0, Some(1000.0), Some(10.0));
        // Padding doubles tokens/s and MFU while real throughput falls.
        let b = summary("instrumented", 55.0, Some(2000.0), Some(8.0));
        let c = compare(&a, &b);
        let get = |n| c.rows.iter().find(|r| r.metric == n).unwrap();
        assert_eq!(get("Samples/s").verdict, Some("worse"));
        assert_eq!(get("MFU").verdict, Some("better"));
        assert_eq!(get("MFU").change, Some(25.0), "points, not percent");
        assert_eq!(get("Cost per 1M tokens").baseline, Some(1.0));
        let gate = c.gate.unwrap();
        assert_eq!(gate.metric, "Samples/s");
        assert!((gate.change_pct + 20.0).abs() < 1e-9);
    }

    #[test]
    fn never_compares_different_kinds_of_mfu() {
        let a = summary("kernel_busy", 90.0, None, None);
        let b = summary("instrumented", 30.0, None, None);
        let c = compare(&a, &b);
        assert!(c.rows.iter().all(|r| r.metric != "MFU"));
        assert!(c.gate.is_none(), "nothing comparable to gate on");
        assert!(c.notes.iter().any(|n| n.contains("not compared")));
    }

    #[test]
    fn never_gates_across_different_hardware() {
        let a = summary("instrumented", 30.0, Some(1000.0), Some(10.0));
        let mut b = summary("instrumented", 30.0, Some(2000.0), Some(20.0));
        b.gpu_name = "Faster GPU".into();
        let c = compare(&a, &b);
        assert!(c.gate.is_none(), "a faster GPU must not hide a regression");
        assert!(c
            .gate_skipped
            .as_deref()
            .unwrap()
            .contains("different hardware"));
        assert!(c.notes.iter().any(|n| n.contains("not judged")));
        // Regression: the note said "not judged" beside "+100.0%  better".
        let verdict = |n| c.rows.iter().find(|r| r.metric == n).unwrap().verdict;
        assert_eq!(verdict("Tokens/s"), None);
        assert_eq!(verdict("Samples/s"), None);
        assert_eq!(verdict(COST_METRIC), Some("better"), "cost is comparable");
        assert!(!render_markdown(&c).contains("| Tokens/s | 1000 | 2000 | +100.0% | ✅"));

        let mut d = summary("instrumented", 30.0, Some(1000.0), Some(10.0));
        d.gpu_count = 2;
        assert!(compare(&a, &d).gate.is_none(), "GPU count matters too");
        assert!(compare(&a, &a).gate_skipped.is_none());
    }

    #[test]
    fn small_changes_are_noise_and_markdown_is_safe() {
        let a = summary("instrumented", 30.0, Some(1000.0), None);
        let mut b = summary("instrumented", 30.5, Some(1010.0), None);
        let c = compare(&a, &b);
        assert!(c
            .rows
            .iter()
            .filter(|r| r.metric == "Tokens/s" || r.metric == "MFU")
            .all(|r| r.verdict == Some("same")));
        b.gpu_name = "x|<img> @someone".into();
        let md = render_markdown(&compare(&a, &b));
        assert!(!md.contains("<img>") && !md.contains("@someone"), "{md}");
    }
}
