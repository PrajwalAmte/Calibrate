//! A finished session, reduced to the figures worth sharing and comparing.
//!
//! Input is either a `--record` file (snapshots) or a `--record-raw` trace,
//! which is run through the same analysis as a live session.

pub mod html;

use std::io::{BufRead, Cursor, Read};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::gpu_specs::SpecDb;
use crate::load::{LoadReport, LOAD_VERSION};
use crate::session::analyzer::{Analyzer, SessionConfig};
use crate::session::state::{snapshot_line, SCHEMA_VERSION};
use crate::trace;

/// The fields of a recorded snapshot that reports use. Everything is optional
/// so that files from other calibrate versions still load.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Snapshot {
    event: String,
    schema_version: u32,
    calibrate_version: String,
    timestamp_ms: u64,
    elapsed_secs: f64,
    gpu_name: String,
    mfu: Mfu,
    breakdown: Split,
    bottleneck: String,
    recommendation: Finding,
    gpus: Vec<Gpu>,
    steps: Option<Steps>,
    wall_clock: Option<WallClock>,
    cost: Option<Cost>,
    warnings: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Mfu {
    mfu_pct: Option<f64>,
    source: String,
    upper_bound: bool,
}

/// Where step time went, in percent.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Split {
    #[serde(skip_serializing)]
    source: String,
    pub compute_pct: f64,
    pub data_wait_pct: f64,
    pub optimizer_pct: f64,
    pub sync_stall_pct: f64,
    pub memory_bound_pct: f64,
    pub other_pct: f64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Finding {
    pub title: String,
    pub action: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Gpu {
    util_pct: Option<f64>,
    sm_active_pct: Option<f64>,
    dram_active_pct: Option<f64>,
    vram_used_mib: Option<f64>,
    peak_vram_mib: Option<f64>,
    vram_total_mib: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Steps {
    p50_ms: f64,
    tokens_per_sec: Option<f64>,
    samples_per_sec: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct WallClock {
    in_steps_pct: f64,
    checkpoint_pct: f64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Cost {
    cost_per_hour: f64,
    spent_usd: f64,
    wasted_usd: f64,
}

/// One moment of the session, for charts.
#[derive(Debug, Clone, Serialize)]
pub struct Point {
    pub t: f64,
    pub mfu: Option<f64>,
    pub samples_per_sec: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub busy_pct: Option<f64>,
    pub vram_gib: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub calibrate_version: String,
    pub started_ms: u64,
    pub duration_secs: f64,
    pub gpu_name: String,
    pub gpu_count: usize,
    /// "instrumented", "tensor_active", "kernel_busy" or "unavailable".
    pub mfu_source: String,
    pub mfu_upper_bound: bool,
    /// Medians over the session, so start-up and one-off stalls do not count.
    pub mfu_pct: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub samples_per_sec: Option<f64>,
    pub step_ms: Option<f64>,
    pub gpu_busy_pct: Option<f64>,
    /// Memory bandwidth in use, from GPM/DCGM counters.
    pub mem_bandwidth_pct: Option<f64>,
    /// Share of the session inside training steps, and saving checkpoints.
    pub in_steps_pct: Option<f64>,
    pub checkpoint_pct: Option<f64>,
    pub peak_vram_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    /// Typical split over the session, adding up to 100; `split_measured` says
    /// whether the hook timed it or it was inferred from counters.
    pub split: Option<Split>,
    pub split_measured: bool,
    pub cost_per_hour: Option<f64>,
    pub spent_usd: Option<f64>,
    pub wasted_usd: Option<f64>,
    pub finding: Finding,
    pub warnings: Vec<String>,
    pub points: Vec<Point>,
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut v: Vec<f64> = values.filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.0
    })
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0u32), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / f64::from(n))
}

/// Median of each kind of time (so warm-up does not skew it), rescaled to 100.
fn typical_split(splits: &[&Split]) -> Option<Split> {
    let mid = |f: fn(&Split) -> f64| median(splits.iter().map(|s| f(s))).unwrap_or(0.0);
    let mut parts = [
        mid(|s| s.compute_pct),
        mid(|s| s.data_wait_pct),
        mid(|s| s.optimizer_pct),
        mid(|s| s.sync_stall_pct),
        mid(|s| s.memory_bound_pct),
        mid(|s| s.other_pct),
    ];
    let total: f64 = parts.iter().sum();
    if total <= 0.0 {
        return None;
    }
    for p in &mut parts {
        *p *= 100.0 / total;
    }
    let [compute, data_wait, optimizer, sync_stall, memory_bound, other] = parts;
    Some(Split {
        source: String::new(),
        compute_pct: compute,
        data_wait_pct: data_wait,
        optimizer_pct: optimizer,
        sync_stall_pct: sync_stall,
        memory_bound_pct: memory_bound,
        other_pct: other,
    })
}

fn source_rank(source: &str) -> u8 {
    match source {
        "instrumented" => 3,
        "tensor_active" => 2,
        "kernel_busy" => 1,
        _ => 0,
    }
}

fn summarise(snapshots: &[Snapshot]) -> Result<Summary> {
    let (Some(first), Some(last)) = (snapshots.first(), snapshots.last()) else {
        bail!(
            "nothing was recorded in it; record a session with \
             `calibrate run --record FILE -- <command>`"
        );
    };
    // Never mix kinds of MFU: use only the best one the session reached.
    let source = snapshots
        .iter()
        .map(|s| s.mfu.source.as_str())
        .max_by_key(|s| source_rank(s))
        .unwrap_or("unavailable")
        .to_string();
    let mfu_of = |s: &Snapshot| s.mfu.mfu_pct.filter(|_| s.mfu.source == source);
    let busy_of = |s: &Snapshot| mean(s.gpus.iter().filter_map(|g| g.sm_active_pct.or(g.util_pct)));
    let vram_of =
        |s: &Snapshot| mean(s.gpus.iter().filter_map(|g| g.vram_used_mib)).map(|m| m / 1024.0);
    let steps = || snapshots.iter().filter_map(|s| s.steps.as_ref());

    let split_measured = snapshots
        .iter()
        .any(|s| s.breakdown.source == "instrumented");
    let wanted = if split_measured {
        "instrumented"
    } else {
        "heuristic"
    };
    let splits: Vec<&Split> = snapshots
        .iter()
        .map(|s| &s.breakdown)
        .filter(|b| b.source == wanted)
        .collect();
    let split = typical_split(&splits);

    let finding = snapshots
        .iter()
        .rev()
        .find(|s| s.bottleneck != "warming_up")
        .unwrap_or(last);
    let cost = last.cost.as_ref();
    // Covers the whole session so far, so the last one says it all.
    let wall_clock = snapshots.iter().rev().find_map(|s| s.wall_clock.as_ref());

    Ok(Summary {
        calibrate_version: last.calibrate_version.clone(),
        started_ms: first.timestamp_ms,
        duration_secs: last.elapsed_secs,
        gpu_name: snapshots
            .iter()
            .rev()
            .find(|s| !s.gpus.is_empty())
            .unwrap_or(last)
            .gpu_name
            .clone(),
        gpu_count: snapshots.iter().map(|s| s.gpus.len()).max().unwrap_or(0),
        mfu_upper_bound: source == "kernel_busy",
        mfu_pct: median(snapshots.iter().filter_map(mfu_of)),
        tokens_per_sec: median(steps().filter_map(|s| s.tokens_per_sec)),
        samples_per_sec: median(steps().filter_map(|s| s.samples_per_sec)),
        step_ms: median(steps().map(|s| s.p50_ms)),
        gpu_busy_pct: median(snapshots.iter().filter_map(busy_of)),
        mem_bandwidth_pct: median(
            snapshots
                .iter()
                .filter_map(|s| mean(s.gpus.iter().filter_map(|g| g.dram_active_pct))),
        ),
        in_steps_pct: wall_clock.map(|w| w.in_steps_pct),
        checkpoint_pct: wall_clock.map(|w| w.checkpoint_pct),
        peak_vram_gib: snapshots
            .iter()
            .flat_map(|s| s.gpus.iter().filter_map(|g| g.peak_vram_mib))
            .reduce(f64::max)
            .map(|m| m / 1024.0),
        vram_total_gib: last
            .gpus
            .iter()
            .filter_map(|g| g.vram_total_mib)
            .reduce(f64::max)
            .map(|m| m / 1024.0),
        split,
        split_measured,
        cost_per_hour: cost.map(|c| c.cost_per_hour),
        spent_usd: cost.map(|c| c.spent_usd),
        wasted_usd: cost.map(|c| c.wasted_usd),
        finding: finding.recommendation.clone(),
        warnings: last.warnings.clone(),
        points: snapshots
            .iter()
            .map(|s| Point {
                t: s.elapsed_secs,
                mfu: mfu_of(s),
                samples_per_sec: s.steps.as_ref().and_then(|x| x.samples_per_sec),
                tokens_per_sec: s.steps.as_ref().and_then(|x| x.tokens_per_sec),
                busy_pct: busy_of(s),
                vram_gib: vram_of(s),
            })
            .collect(),
        mfu_source: source,
    })
}

/// Settings that only matter when re-analysing a raw trace.
#[derive(Debug, Clone, Copy, Default)]
pub struct TraceOptions {
    pub cost_per_hour: Option<f64>,
    pub target_mfu: Option<f32>,
}

/// What a file can hold. The names are the ones the report page looks for.
#[derive(Debug, Serialize)]
pub enum Recording {
    /// A training session.
    #[serde(rename = "summary")]
    Session(Box<Summary>),
    /// A load test of a model server.
    #[serde(rename = "load")]
    Load(Box<LoadReport>),
}

/// A recording, and what to know about the file it came from.
#[derive(Debug)]
pub struct Loaded {
    pub recording: Recording,
    pub note: Option<String>,
}

const NOT_A_RECORDING: &str = "not a calibrate recording";

/// Read a load test, or summarise a session or raw trace. `specs` is only called for a trace: a
/// recording already holds the results.
pub fn read(
    mut input: impl BufRead,
    options: TraceOptions,
    specs: impl FnOnce() -> SpecDb,
) -> Result<Loaded> {
    let mut first = String::new();
    input.read_line(&mut first).context(NOT_A_RECORDING)?;
    let is_trace = first.contains("\"calibrate_trace\"");
    // On one line as calibrate writes it, or formatted by another tool.
    let is_load = first.contains("\"calibrate_load\"") || first.trim() == "{";
    let input = Cursor::new(first).chain(input);
    if is_load {
        return Ok(Loaded {
            recording: Recording::Load(Box::new(read_load(input)?)),
            note: None,
        });
    }
    let (snapshots, note) = if is_trace {
        (analyse_trace(input, options, specs())?, None)
    } else {
        read_recorded(input)?
    };
    Ok(Loaded {
        recording: Recording::Session(Box::new(summarise(&snapshots)?)),
        note,
    })
}

fn read_load(input: impl Read) -> Result<LoadReport> {
    let v: serde_json::Value = serde_json::from_reader(input).context(NOT_A_RECORDING)?;
    let version = v["calibrate_load"].as_u64().context(NOT_A_RECORDING)?;
    if version > LOAD_VERSION.into() {
        bail!("written by a newer calibrate (load test {version}); please upgrade");
    }
    let mut report: LoadReport = serde_json::from_value(v).context("the load test is damaged")?;
    // A report is made to be shared, so it names neither the server's address nor
    // the folder of a model that is called by its path.
    report.url.clear();
    if report.model.starts_with('/') {
        let name = report.model.trim_end_matches('/').rsplit('/').next();
        report.model = name.unwrap_or_default().to_string();
    }
    Ok(report)
}

fn read_recorded(input: impl BufRead) -> Result<(Vec<Snapshot>, Option<String>)> {
    let mut out = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.with_context(|| format!("line {} is not readable", n + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let s: Snapshot = match serde_json::from_str(&line) {
            Ok(s) => s,
            // A job killed mid-write leaves a partial last line.
            Err(_) if !out.is_empty() => {
                let note = format!(
                    "line {} is incomplete or damaged, so the report ends before it",
                    n + 1
                );
                return Ok((out, Some(note)));
            }
            Err(e) => return Err(e).context(NOT_A_RECORDING),
        };
        if s.schema_version > SCHEMA_VERSION {
            bail!(
                "written by a newer calibrate (schema {}); please upgrade",
                s.schema_version
            );
        }
        if s.event == "snapshot" {
            out.push(s);
        }
    }
    Ok((out, None))
}

fn analyse_trace(
    input: impl BufRead,
    options: TraceOptions,
    specs: SpecDb,
) -> Result<Vec<Snapshot>> {
    let (header, ticks) = trace::read(input)?;
    let header = header.context("trace has no header")?;
    let mut analyzer = Analyzer::new(
        SessionConfig {
            mode: "replay".into(),
            pid: None,
            backend: header.backend,
            metrics_source: header.metrics_source,
            scope: header.scope,
            hostname: String::new(),
            cost_per_hour: options.cost_per_hour,
            target_mfu: options.target_mfu,
            warnings: Vec::new(),
        },
        specs,
    );
    ticks
        .into_iter()
        .map(|t| Ok(serde_json::from_str(&snapshot_line(&analyzer.ingest(t))?)?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(t: f64, source: &str, mfu: f64, tps: Option<f64>) -> String {
        let steps = tps.map_or("null".to_string(), |v| {
            format!(r#"{{"p50_ms":100,"tokens_per_sec":{v},"samples_per_sec":8}}"#)
        });
        format!(
            r#"{{"event":"snapshot","schema_version":1,"elapsed_secs":{t},"gpu_name":"G",
            "mfu":{{"mfu_pct":{mfu},"source":"{source}"}},"steps":{steps},
            "breakdown":{{"source":"instrumented","compute_pct":80,"data_wait_pct":20}},
            "bottleneck":"data_loader","recommendation":{{"title":"T","action":"A"}},
            "gpus":[{{"util_pct":90,"vram_used_mib":1024,"peak_vram_mib":2048,"vram_total_mib":4096}}]}}"#
        )
        .replace('\n', "")
    }

    fn load(lines: &[String]) -> Result<Loaded> {
        read(lines.join("\n").as_bytes(), TraceOptions::default(), || {
            unreachable!("only a trace needs GPU specs")
        })
    }

    fn session(loaded: Result<Loaded>) -> Summary {
        match loaded.unwrap().recording {
            Recording::Session(s) => *s,
            Recording::Load(_) => panic!("not a session"),
        }
    }

    #[test]
    fn uses_only_the_best_mfu_source_and_medians() {
        let s = session(load(&[
            snapshot(0.0, "kernel_busy", 60.0, None),
            snapshot(1.0, "instrumented", 10.0, Some(100.0)),
            snapshot(2.0, "instrumented", 12.0, Some(300.0)),
            snapshot(3.0, "instrumented", 11.0, Some(200.0)),
        ]));
        assert_eq!(s.mfu_source, "instrumented");
        assert_eq!(s.mfu_pct, Some(11.0), "busy time never mixes in");
        assert_eq!(s.tokens_per_sec, Some(200.0));
        assert_eq!(s.points[0].mfu, None);
        assert_eq!(s.peak_vram_gib, Some(2.0));
        assert!(s.split_measured);
    }

    #[test]
    fn the_time_split_ignores_a_slow_start_and_adds_to_100() {
        let split = |compute, data_wait| Split {
            compute_pct: compute,
            data_wait_pct: data_wait,
            ..Default::default()
        };
        let all = [split(100.0, 0.0), split(30.0, 70.0), split(28.0, 72.0)];
        let t = typical_split(&all.iter().collect::<Vec<_>>()).unwrap();
        assert!((t.data_wait_pct - 70.0).abs() < 0.1, "{t:?}");
        assert!((t.compute_pct + t.data_wait_pct - 100.0).abs() < 1e-9);
        assert!(typical_split(&[]).is_none());
    }

    #[test]
    fn tolerates_a_truncated_last_line_but_not_other_files() {
        let killed = load(&[
            snapshot(0.0, "instrumented", 10.0, None),
            r#"{"event":"snap"#.to_string(),
        ])
        .unwrap();
        let note = killed.note.clone().unwrap();
        assert!(note.starts_with("line 2 is incomplete"));
        assert_eq!(session(Ok(killed)).points.len(), 1);

        let refused = |bytes: &[u8], why: &str| {
            let e = read(bytes, TraceOptions::default(), SpecDb::builtin).unwrap_err();
            assert!(e.to_string().contains(why), "{e:#}");
        };
        refused(b"hello", NOT_A_RECORDING);
        refused(b"\x89PNG\r\n\x1a\n\0\0", NOT_A_RECORDING);
        refused(b"", "nothing was recorded");
        refused(
            br#"{"event":"snapshot","schema_version":99}"#,
            "newer calibrate",
        );
        refused(b"{\n  \"model_path\": \"m.onnx\"\n}", NOT_A_RECORDING);
        refused(br#"{"calibrate_load":2}"#, "newer calibrate");
        refused(br#"{"calibrate_load":1}"#, "damaged");
        refused(
            br#"{"calibrate_trace":1,"calibrate_version":"0","backend":"x","metrics_source":"x","scope":"process"}"#,
            "no samples",
        );
    }

    #[test]
    fn a_shared_load_test_names_no_address_or_folder() {
        let saved = include_str!("../../../../tests/fixtures/load_test.json");
        let model = |name: &str| {
            let saved = saved.replace("example/model-8b", name);
            match load(&[saved]).unwrap().recording {
                Recording::Load(r) => {
                    assert_eq!(r.url, "");
                    r.model
                }
                Recording::Session(_) => panic!("not a load test"),
            }
        };
        assert_eq!(model("/home/me/models/llama-8b.gguf"), "llama-8b.gguf");
        assert_eq!(model("/home/me/llama-8b/"), "llama-8b");
        assert_eq!(model("example/model-8b"), "example/model-8b");
    }

    #[test]
    fn load_tests_open_on_one_line_or_formatted() {
        let saved = include_str!("../../../../tests/fixtures/load_test.json");
        let formatted: serde_json::Value = serde_json::from_str(saved).unwrap();
        let formatted = serde_json::to_string_pretty(&formatted).unwrap();
        for text in [saved, &formatted] {
            let loaded = read(text.as_bytes(), TraceOptions::default(), SpecDb::builtin);
            match loaded.unwrap().recording {
                Recording::Load(r) => assert_eq!(r.levels.len(), 3),
                Recording::Session(_) => panic!("not a load test"),
            }
        }
    }

    #[test]
    fn raw_traces_are_analysed() {
        let trace: &[u8] = include_bytes!("../../../../tests/fixtures/hooked_instrumented.jsonl");
        let options = TraceOptions {
            cost_per_hour: Some(2.0),
            ..Default::default()
        };
        let s = session(read(trace, options, SpecDb::builtin));
        assert_eq!(s.mfu_source, "instrumented");
        assert!(s.tokens_per_sec.is_some());
        assert_eq!(s.cost_per_hour, Some(2.0));
    }
}
