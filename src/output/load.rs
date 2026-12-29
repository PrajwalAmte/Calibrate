//! The result of `calibrate load` as text.

use calibrate_core::load::{Latency, Level, LoadReport, ENOUGH_REQUESTS};

use crate::output::summary::{terminal_width, wrap_words};

fn ms(v: f64) -> String {
    match v {
        v if v < 10.0 => format!("{v:.1} ms"),
        v if v < 10_000.0 => format!("{v:.0} ms"),
        v => format!("{:.1} s", v / 1e3),
    }
}

fn known(v: Option<String>) -> String {
    v.unwrap_or_else(|| "n/a".into())
}

/// Columns that share a heading.
struct Group {
    title: &'static str,
    /// Name and one cell per level.
    columns: Vec<(&'static str, Vec<String>)>,
}

fn table(groups: &[Group], best: impl Fn(usize) -> bool) -> String {
    let mut lines = vec![String::from(" "); 2];
    for row in 0..groups[0].columns[0].1.len() {
        lines.push(if best(row) { ">" } else { " " }.into());
    }
    for group in groups {
        let width = |(name, cells): &(&str, Vec<String>)| {
            let cells = cells.iter().map(|c| c.chars().count());
            cells.chain([name.len()]).max().unwrap_or(0) + 2
        };
        let total: usize = group.columns.iter().map(width).sum();
        // The first column makes room for a long title.
        let mut extra = (group.title.len() + 2).saturating_sub(total);
        lines[0] += &format!("{:>w$}", group.title, w = total + extra);
        for column in &group.columns {
            let w = width(column) + std::mem::take(&mut extra);
            let cells = std::iter::once(column.0).chain(column.1.iter().map(String::as_str));
            for (line, cell) in lines[1..].iter_mut().zip(cells) {
                *line += &format!("{cell:>w$}");
            }
        }
    }
    lines
        .iter()
        .map(|l| format!("{}\n", l.trim_end()))
        .collect()
}

fn groups(report: &LoadReport) -> Vec<Group> {
    let levels = &report.levels;
    let column = |name, cell: &dyn Fn(&Level) -> String| (name, levels.iter().map(cell).collect());
    let single = |name, cell: &dyn Fn(&Level) -> String| Group {
        title: "",
        columns: vec![column(name, cell)],
    };
    let latency = |title, of: fn(&Level) -> Option<Latency>| Group {
        title,
        columns: vec![
            column("p50", &|l| known(of(l).map(|t| ms(t.p50_ms)))),
            column("p95", &|l| {
                let rough = if l.answered() < ENOUGH_REQUESTS {
                    "~"
                } else {
                    ""
                };
                known(of(l).map(|t| format!("{rough}{}", ms(t.p95_ms))))
            }),
        ],
    };
    let mut out = vec![
        single("At once", &|l| l.concurrency.to_string()),
        latency("First token", |l| l.ttft),
        latency("Time per token", |l| l.itl),
        single("Tokens/s", &|l| match l.tokens_per_sec {
            rate if rate < 10.0 => format!("{rate:.1}"),
            rate => format!("{rate:.0}"),
        }),
        single("Requests", &|l| l.requests.to_string()),
    ];
    if levels.iter().any(|l| l.failed > 0) {
        out.push(single("Failed", &|l| l.failed.to_string()));
    }
    if levels.iter().any(|l| l.gpu.is_some()) {
        out.push(single("GPU busy", &|l| {
            known(
                l.gpu
                    .as_ref()
                    .and_then(|g| g.busy_pct)
                    .map(|p| format!("{p:.0}%")),
            )
        }));
    }
    if levels.iter().any(|l| l.usd_per_million_tokens.is_some()) {
        out.push(single("$/1M tokens", &|l| {
            known(l.usd_per_million_tokens.map(|c| format!("{c:.2}")))
        }));
    }
    out
}

/// More about the GPU and the server than fits in the table.
fn details(level: &Level) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(g) = &level.gpu {
        let vram = g.vram_used_gib.zip(g.vram_total_gib);
        let parts: Vec<String> = [
            g.tensor_active_pct
                .map(|p| format!("tensor cores {p:.0}% active")),
            g.dram_active_pct
                .map(|p| format!("memory bandwidth {p:.0}% used")),
            vram.map(|(used, total)| format!("memory {used:.1} of {total:.1} GiB")),
            g.power_w.map(|w| format!("{w:.0} W")),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !parts.is_empty() {
            out.push(format!("GPU: {}", parts.join(", ")));
        }
    }
    if let Some(s) = &level.server {
        let parts: Vec<String> = [
            s.running.map(|n| format!("{n:.0} running")),
            s.waiting.map(|n| format!("{n:.0} waiting")),
            s.kv_cache_pct.map(|p| format!("KV cache {p:.0}% full")),
            s.preemptions
                .filter(|n| *n > 0.0)
                .map(|n| format!("{n:.0} preempted")),
        ]
        .into_iter()
        .flatten()
        .collect();
        out.push(format!("Server: {}", parts.join(", ")));
    }
    out
}

pub fn terminal(report: &LoadReport) -> String {
    let on = report
        .server
        .name()
        .map(|n| format!(" on {n}"))
        .unwrap_or_default();
    let mut out = format!("\nLoad test of {}{on} at {}\n", report.model, report.url);
    let w = &report.workload;
    out += &format!(
        "  Each request : {} prompt tokens, {} reply tokens; each level {} s\n",
        w.prompt_tokens, w.output_tokens, report.duration_secs
    );
    if let Some(gpu) = &report.gpu_name {
        out += &format!("  GPU          : {gpu}\n");
    }
    out.push('\n');
    let best = |row: usize| Some(report.levels[row].concurrency) == report.best_concurrency;
    out += &table(&groups(report), best);
    out.push('\n');

    let indent = 17;
    let mut line = |name: &str, text: &str| {
        let text = wrap_words(text, terminal_width(), indent);
        out += &format!("  {name:<13}: {text}\n");
    };
    if report.levels.len() > 1 {
        if let Some(best) = report.best_concurrency {
            line(
                "> Best level",
                &format!("{best} at once, the fewest that reach 95% of the top throughput"),
            );
        }
    }
    if let Some(top) = report.levels.last() {
        for detail in details(top) {
            line(&format!("With {}", top.concurrency), &detail);
        }
    }
    line("Finding", &report.finding.title);
    line("Fix", &report.finding.action);
    for warning in &report.warnings {
        line("Note", warning);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use calibrate_core::load::{Server, Workload};
    use calibrate_core::report::Finding;

    fn latency(p50: f64, p95: f64) -> Option<Latency> {
        Some(Latency {
            p50_ms: p50,
            p95_ms: p95,
            p99_ms: p95,
            p50_low_ms: p50,
            p50_high_ms: p50,
        })
    }

    #[test]
    fn the_table_lines_up_and_marks_the_best_level() {
        let level = |concurrency, requests, tokens_per_sec| Level {
            concurrency,
            requests,
            ttft: latency(45.2, 12_000.0),
            itl: latency(9.31, 14.0),
            tokens_per_sec,
            ..Default::default()
        };
        let mut report = LoadReport {
            calibrate_load: 1,
            calibrate_version: "x".into(),
            started_ms: 0,
            url: "http://localhost:8000/v1".into(),
            model: "m".into(),
            server: Server::Vllm,
            workload: Workload {
                api: "chat".into(),
                prompt_tokens: 512,
                output_tokens: 128,
            },
            duration_secs: 30.0,
            network_ms: None,
            gpu_name: None,
            cost_per_hour: Some(3.6),
            levels: vec![level(1, 9, 100.0), level(32, 200, 1000.0)],
            best_concurrency: None,
            finding: Finding::default(),
            warnings: vec![],
        };
        report.levels[1].failed = 1;
        report.conclude(None);
        let text = terminal(&report);
        for line in [
            "Load test of m on vLLM at http://localhost:8000/v1\n",
            "               First token  Time per token\n",
            "   At once    p50      p95     p50     p95  Tokens/s  Requests  Failed  $/1M tokens\n",
            "         1  45 ms  ~12.0 s  9.3 ms  ~14 ms       100         9       0        10.00\n",
            ">       32  45 ms   12.0 s  9.3 ms   14 ms      1000       200       1         1.00\n",
            "  > Best level : 32 at once,",
        ] {
            assert!(text.contains(line), "{line}\n{text}");
        }
    }
}
