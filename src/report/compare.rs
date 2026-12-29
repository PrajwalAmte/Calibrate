//! Two recordings side by side, and the pass/fail rule CI uses.

use anyhow::{bail, Result};
use calibrate_core::load::{Latency, Level, LoadReport};
use serde::Serialize;

use super::{Recording, Summary};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Better {
    Higher,
    Lower,
    /// Context only: neither direction is good in itself.
    Neither,
}

#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub metric: String,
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

/// The figure that decides whether a change made things slower.
#[derive(Debug, Clone, Serialize)]
pub struct Gate {
    pub metric: String,
    /// Relative change in percent; negative is slower.
    pub change_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    #[serde(skip)]
    title: &'static str,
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
    metric: impl Into<String>,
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
        metric: metric.into(),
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

pub fn compare(a: &Recording, b: &Recording) -> Result<Comparison> {
    Ok(match (a, b) {
        (Recording::Session(a), Recording::Session(b)) => sessions(a, b),
        (Recording::Load(a), Recording::Load(b)) => load_tests(a, b),
        _ => bail!("one file is a training session and the other a load test"),
    })
}

fn sessions(a: &Summary, b: &Summary) -> Comparison {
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
            metric: r.metric.clone(),
            change_pct: (b - a) / a * 100.0,
        })
    });
    // Throughput on one GPU says nothing about a change measured on another:
    // a faster runner would hide a regression, a slower one would invent one.
    let (gate, gate_skipped) = match gate {
        Some(_) if !same_hardware => (
            None,
            Some(format!(
                "the runs used different hardware ({} x{} vs {} x{}); record the baseline on \
                 the same GPU type and count",
                a.gpu_name, a.gpu_count, b.gpu_name, b.gpu_count
            )),
        ),
        g => (g, None),
    };
    Comparison {
        title: "training performance",
        rows,
        gate,
        gate_skipped,
        notes,
    }
}

/// Level by level, for every level that both tests have.
fn load_tests(a: &LoadReport, b: &LoadReport) -> Comparison {
    let mut notes = Vec::new();
    // What is asked of the server, and on what, must be the same for the figures to
    // say anything about the change. The model and the server may be the change.
    let mut skipped = None;
    if a.workload != b.workload {
        skipped = Some("the requests differ in length or API".to_string());
    } else if let (Some(x), Some(y)) = (&a.gpu_name, &b.gpu_name) {
        if x != y {
            skipped = Some(format!(
                "the servers ran on different hardware ({x} vs {y})"
            ));
        }
    }
    if a.model != b.model {
        notes.push(format!("Different models: {} vs {}.", a.model, b.model));
    }
    let comparable = skipped.is_none();
    let pairs: Vec<(&Level, &Level)> = a
        .levels
        .iter()
        .filter_map(|x| Some((x, b.levels.iter().find(|y| y.concurrency == x.concurrency)?)))
        .collect();
    if pairs.is_empty() {
        skipped = Some("the tests have no level in common".into());
    }

    let mut rows = Vec::new();
    let mut gates = Vec::new();
    for (x, y) in pairs {
        let name = |metric: &str| format!("{metric}, {} at once", x.concurrency);
        let answered = |l: &Level| 100.0 - l.failed as f64 / l.requests.max(1) as f64 * 100.0;
        let p50 = |t: Option<Latency>| t.map(|t| (t.p50_ms, t.p50_low_ms, t.p50_high_ms));
        let p95 = |t: Option<Latency>| t.map(|t| t.p95_ms);
        let rate = |l: &Level| {
            (l.answered() > 0).then_some((
                l.tokens_per_sec,
                l.tokens_per_sec_low,
                l.tokens_per_sec_high,
            ))
        };
        // Figures with an interval count for the gate.
        let mut judged =
            |metric: &str, unit, better, x: Option<(f64, f64, f64)>, y: Option<(f64, f64, f64)>| {
                let mut row = row(name(metric), unit, better, x.map(|x| x.0), y.map(|y| y.0));
                let overlap = x.zip(y).is_some_and(|(x, y)| x.1 <= y.2 && y.1 <= x.2);
                if overlap && row.verdict.is_some() {
                    row.verdict = Some("same");
                }
                if let Some(change) = row.change {
                    let slower = if better == Better::Lower {
                        -change
                    } else {
                        change
                    };
                    gates.push(Gate {
                        metric: row.metric.clone(),
                        change_pct: if overlap { 0.0 } else { slower },
                    });
                }
                rows.push(row);
            };
        judged("Tokens/s", "/s", Better::Higher, rate(x), rate(y));
        judged(
            "First token p50",
            "ms",
            Better::Lower,
            p50(x.ttft),
            p50(y.ttft),
        );
        judged(
            "Time per token p50",
            "ms",
            Better::Lower,
            p50(x.itl),
            p50(y.itl),
        );
        // The slowest few vary by themselves: shown, but not judged.
        rows.push(row(
            name("First token p95"),
            "ms",
            Better::Neither,
            p95(x.ttft),
            p95(y.ttft),
        ));
        if x.failed + y.failed > 0 {
            let (x, y) = (answered(x), answered(y));
            rows.push(row(name("Answered"), "%", Better::Higher, Some(x), Some(y)));
            gates.push(Gate {
                metric: name("Answered"),
                change_pct: y - x,
            });
        }
        rows.push(row(
            name(COST_METRIC),
            "USD",
            Better::Lower,
            x.usd_per_million_tokens,
            y.usd_per_million_tokens,
        ));
    }
    rows.retain(|r| r.baseline.is_some() || r.current.is_some());
    if let Some(why) = &skipped {
        notes.push(format!("Not judged: {why}."));
    }
    if !comparable {
        rows.iter_mut().for_each(|r| r.verdict = None);
    }
    // The worst change decides.
    let gate = gates
        .into_iter()
        .min_by(|a, b| a.change_pct.total_cmp(&b.change_pct))
        .filter(|_| skipped.is_none());
    Comparison {
        title: "load test",
        rows,
        gate,
        gate_skipped: skipped,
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
    let width = c.rows.iter().map(|r| r.metric.len()).max().unwrap_or(0);
    let width = width.max(20);
    let mut out = format!(
        "{:<width$} {:>12} {:>12} {:>11}\n",
        "", "baseline", "current", "change"
    );
    for r in &c.rows {
        out.push_str(&format!(
            "{:<width$} {:>12} {:>12} {:>11}  {}\n",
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
    let mut out = format!(
        "### calibrate: {}\n\n\
         | Metric | Baseline | Current | Change | |\n|---|---:|---:|---:|---|\n",
        c.title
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
        let c = sessions(&a, &b);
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
        let c = sessions(&a, &b);
        assert!(c.rows.iter().all(|r| r.metric != "MFU"));
        assert!(c.gate.is_none(), "nothing comparable to gate on");
        assert!(c.notes.iter().any(|n| n.contains("not compared")));
    }

    #[test]
    fn never_gates_across_different_hardware() {
        let a = summary("instrumented", 30.0, Some(1000.0), Some(10.0));
        let mut b = summary("instrumented", 30.0, Some(2000.0), Some(20.0));
        b.gpu_name = "Faster GPU".into();
        let c = sessions(&a, &b);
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
        assert!(sessions(&a, &d).gate.is_none(), "GPU count matters too");
        assert!(sessions(&a, &a).gate_skipped.is_none());
    }

    #[test]
    fn small_changes_are_noise_and_markdown_is_safe() {
        let a = summary("instrumented", 30.0, Some(1000.0), None);
        let mut b = summary("instrumented", 30.5, Some(1010.0), None);
        let c = sessions(&a, &b);
        assert!(c
            .rows
            .iter()
            .filter(|r| r.metric == "Tokens/s" || r.metric == "MFU")
            .all(|r| r.verdict == Some("same")));
        b.gpu_name = "x|<img> @someone".into();
        let md = render_markdown(&sessions(&a, &b));
        assert!(!md.contains("<img>") && !md.contains("@someone"), "{md}");
    }

    fn load_test() -> LoadReport {
        let file = include_str!("../../tests/fixtures/load_test.json");
        serde_json::from_str(file).unwrap()
    }

    /// Change the latency and the throughput of one level by a factor.
    fn slower(mut r: LoadReport, level: usize, factor: f64) -> LoadReport {
        let l = &mut r.levels[level];
        for t in [&mut l.ttft, &mut l.itl].into_iter().flatten() {
            t.p50_ms *= factor;
            t.p50_low_ms *= factor;
            t.p50_high_ms *= factor;
        }
        l.tokens_per_sec /= factor;
        l.tokens_per_sec_low /= factor;
        l.tokens_per_sec_high /= factor;
        r
    }

    #[test]
    fn the_worst_level_of_a_load_test_decides() {
        let a = load_test();
        let c = load_tests(&a, &slower(load_test(), 1, 1.25));
        let gate = c.gate.as_ref().unwrap();
        assert!(gate.metric.ends_with("p50, 64 at once"), "{gate:?}");
        assert!((gate.change_pct + 25.0).abs() < 1e-9);
        let verdict = |metric: &str| {
            let row = c.rows.iter().find(|r| r.metric == metric);
            row.expect(metric).verdict
        };
        assert_eq!(verdict("Tokens/s, 64 at once"), Some("worse"));
        assert_eq!(verdict("Tokens/s, 1 at once"), Some("same"));
        assert_eq!(verdict("First token p95, 64 at once"), None);
        assert!(render_markdown(&c).starts_with("### calibrate: load test"));

        let faster = load_tests(&slower(load_test(), 1, 1.25), &a);
        assert_eq!(
            faster.gate.unwrap().change_pct,
            0.0,
            "the rest is unchanged"
        );
    }

    #[test]
    fn differences_within_the_noise_never_fail_the_gate() {
        // 3% slower, but each figure is only known to within 2%.
        let c = load_tests(&load_test(), &slower(load_test(), 1, 1.03));
        assert_eq!(c.gate.unwrap().change_pct, 0.0);
        assert!(c.rows.iter().all(|r| r.verdict != Some("worse")));
    }

    #[test]
    fn requests_that_newly_fail_count_as_a_regression() {
        let mut b = load_test();
        b.levels[2].failed = 131;
        let gate = load_tests(&load_test(), &b).gate.unwrap();
        assert_eq!(gate.metric, "Answered, 256 at once");
        assert!((gate.change_pct + 20.0).abs() < 1e-9);
    }

    #[test]
    fn load_tests_that_asked_for_something_else_are_not_judged() {
        let a = load_test();
        let mut longer = load_test();
        longer.workload.prompt_tokens = 2048;
        let mut elsewhere = load_test();
        elsewhere.gpu_name = Some("NVIDIA A100-SXM4-80GB".into());
        let mut other_levels = load_test();
        other_levels
            .levels
            .iter_mut()
            .for_each(|l| l.concurrency += 1);
        for (b, why) in [
            (longer, "differ in length"),
            (elsewhere, "different hardware"),
            (other_levels, "no level in common"),
        ] {
            let c = load_tests(&a, &b);
            assert!(c.gate.is_none());
            assert!(c.gate_skipped.unwrap().contains(why));
            assert!(c.rows.iter().all(|r| r.verdict.is_none()));
        }
        // Another model may be the very change to judge.
        let mut model = load_test();
        model.model = "smaller".into();
        let c = load_tests(&a, &model);
        assert!(c.gate.is_some() && c.notes[0].contains("Different models"));
    }
}
