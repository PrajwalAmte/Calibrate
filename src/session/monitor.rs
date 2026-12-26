//! One monitored session: samples in; recordings, exported metrics and rendered
//! output out. `calibrate watch` and `calibrate run` both use this.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use calibrate_core::session::analyzer::{Analyzer, SessionConfig};
use tracing::{info, warn};

use crate::cli::{MetricsSource, MonitorArgs};
use crate::collectors::replay::TraceWriter;
use crate::collectors::runner::{self, RunnerConfig, RunnerInfo, Target};
use crate::collectors::{hook, Tick};
use crate::export::{otlp, prometheus};
use crate::output::json::session_end_line;
use crate::output::OutputRenderer;
use crate::session::state::{new_snapshot_channel, snapshot_line, SessionSnapshot};

/// The options of a session: flags, then the config file, then defaults.
#[derive(Debug, Clone)]
pub struct Settings {
    pub interval: Duration,
    /// `None`: chosen for the GPUs in use.
    pub target_mfu: Option<f32>,
    pub cost_per_hour: Option<f64>,
    pub metrics_source: MetricsSource,
    pub hook_dir: PathBuf,
    pub record: Option<PathBuf>,
    pub record_raw: Option<PathBuf>,
    pub prometheus_listen: Option<String>,
    pub otlp_endpoint: Option<String>,
    pub otlp_headers: Vec<(String, String)>,
}

impl Settings {
    pub fn resolve(args: MonitorArgs, default_interval: f64) -> Result<Self> {
        let file = crate::config::get().file.watch.clone();
        // Flags are checked while parsing; these are for the config file.
        let interval = args.interval.or(file.interval).unwrap_or(default_interval);
        if !(0.1..=3600.0).contains(&interval) {
            bail!("watch interval must be between 0.1 and 3600 seconds (got {interval})");
        }
        let target_mfu = args.target_mfu.or(file.target_mfu);
        if let Some(t) = target_mfu.filter(|t| !(*t > 0.0 && *t <= 100.0)) {
            bail!("target_mfu must be in (0, 100] (got {t})");
        }
        let cost_per_hour = args.cost_per_hour.or(file.cost_per_hour);
        if cost_per_hour.is_some_and(|c| !c.is_finite() || c < 0.0) {
            bail!("cost_per_hour must be zero or positive");
        }
        Ok(Self {
            interval: Duration::from_secs_f64(interval),
            target_mfu,
            cost_per_hour,
            metrics_source: args
                .metrics_source
                .or(file.metrics_source)
                .unwrap_or(MetricsSource::Auto),
            hook_dir: args
                .hook_dir
                .or(file.hook_dir)
                .unwrap_or_else(hook::default_dir),
            record: args.record,
            record_raw: args.record_raw,
            prometheus_listen: args.prometheus_listen.or(file.prometheus_listen),
            otlp_endpoint: args.otlp_endpoint.or(file.otlp_endpoint),
            otlp_headers: args.otlp_headers,
        })
    }

    /// Start sampling `target`.
    pub fn collect(
        &self,
        target: Target,
        stop: &Arc<AtomicBool>,
    ) -> Result<(flume::Receiver<Tick>, RunnerInfo)> {
        let config = RunnerConfig {
            target,
            interval: self.interval,
            metrics_source: self.metrics_source,
            hook_dir: self.hook_dir.clone(),
        };
        runner::spawn(config, stop.clone())
    }
}

/// A running collector and what it is collecting.
pub struct Source {
    pub ticks: flume::Receiver<Tick>,
    pub info: RunnerInfo,
    /// "process", "device" or "replay".
    pub mode: &'static str,
    pub pid: Option<u32>,
}

/// Analyse, record, export and render every sample until the source ends,
/// `duration` has passed, the renderer quits or `stop` is set. Returns the last
/// snapshot, if there was any.
///
/// `renderer` is called once setup messages are out, because the dashboard
/// takes over the screen.
pub async fn monitor(
    settings: Settings,
    source: Source,
    duration: Option<Duration>,
    stop: Arc<AtomicBool>,
    renderer: impl FnOnce() -> Result<Box<dyn OutputRenderer>>,
) -> Result<Option<SessionSnapshot>> {
    let info = source.info;
    info!(mode = source.mode, backend = %info.backend, source = %info.metrics_source, "collection started");

    let mut raw_recording = match &settings.record_raw {
        Some(path) => Some(TraceWriter::create(path, &info, settings.interval)?),
        None => None,
    };
    let mut recording = match &settings.record {
        Some(path) => Some(BufWriter::new(
            File::create(path).with_context(|| format!("creating {}", path.display()))?,
        )),
        None => None,
    };

    // May touch the network, bounded by a short timeout.
    let specs = tokio::task::spawn_blocking(crate::gpu_specs::load)
        .await
        .context("GPU spec loading panicked")?;
    let mut analyzer = Analyzer::new(
        SessionConfig {
            mode: source.mode.to_string(),
            pid: source.pid,
            backend: info.backend,
            metrics_source: info.metrics_source,
            scope: info.scope,
            hostname: crate::util::hostname(),
            cost_per_hour: settings.cost_per_hour,
            target_mfu: settings.target_mfu,
            warnings: info.warnings,
        },
        specs,
    );

    let (latest, exported) = new_snapshot_channel();
    if let Some(addr) = &settings.prometheus_listen {
        let bound = prometheus::serve(addr, exported.clone()).await?;
        eprintln!("[calibrate] Prometheus metrics on http://{bound}/metrics");
    }
    let otlp_task = match settings.otlp_endpoint {
        Some(endpoint) => {
            let url = otlp::metrics_url(&endpoint);
            let config = otlp::OtlpConfig {
                endpoint,
                headers: settings.otlp_headers,
                min_interval: settings.interval.max(Duration::from_secs(1)),
            };
            let task = otlp::spawn(config, exported)?;
            eprintln!("[calibrate] Pushing OTLP metrics to {url}");
            Some(task)
        }
        None => None,
    };

    let mut renderer = renderer()?;
    let started = Instant::now();
    let mut last: Option<SessionSnapshot> = None;
    while !stop.load(Ordering::Relaxed) {
        tokio::select! {
            tick = source.ticks.recv_async() => {
                let Ok(tick) = tick else {
                    info!("collector finished");
                    break;
                };
                if let Some(w) = &mut raw_recording {
                    if let Err(e) = w.write(&tick) {
                        warn!("--record-raw write failed: {e}");
                    }
                }
                let snapshot = analyzer.ingest(tick);
                if let Some(w) = &mut recording {
                    let _ = snapshot_line(&snapshot).map(|line| write_line(w, &line));
                }
                let _ = latest.send(Some(snapshot.clone()));
                renderer.render(&snapshot);
                last = Some(snapshot);
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {
                if let Some(snapshot) = &last {
                    renderer.refresh(snapshot);
                }
            }
        }
        if renderer.quit_requested() || duration.is_some_and(|d| started.elapsed() >= d) {
            break;
        }
    }
    stop.store(true, Ordering::Relaxed);

    drop(latest); // closes the channel: the OTLP task pushes once more and ends
    renderer.finish(last.as_ref());
    if let Some(w) = &mut recording {
        write_line(w, &session_end_line(last.as_ref()));
    }
    if let Some(task) = otlp_task {
        let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
    }
    Ok(last)
}

/// Write one line and flush it, so a recording survives a crash. A full disk
/// must not stop the session.
fn write_line(w: &mut BufWriter<File>, line: &str) {
    if let Err(e) = writeln!(w, "{line}").and_then(|()| w.flush()) {
        warn!("--record write failed: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectors::testing::{gpu, tick};
    use crate::collectors::GpuScope;
    use crate::metrics::mfu::MfuSource;
    use crate::output::NullRenderer;
    use crate::session::state::SCHEMA_VERSION;

    #[tokio::test]
    async fn analyses_and_records_every_tick_until_the_collector_closes() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            interval: Duration::from_secs(2),
            target_mfu: None,
            cost_per_hour: None,
            metrics_source: MetricsSource::Auto,
            hook_dir: dir.path().into(),
            record: Some(dir.path().join("snapshots.jsonl")),
            record_raw: Some(dir.path().join("raw.jsonl")),
            prometheus_listen: None,
            otlp_endpoint: None,
            otlp_headers: vec![],
        };
        let (tx, ticks) = flume::bounded(64);
        for i in 0..20 {
            tx.send(tick(i * 2000, vec![gpu(0, 80.0)], Some(120.0)))
                .unwrap();
        }
        drop(tx);
        let source = Source {
            ticks,
            info: RunnerInfo {
                scope: GpuScope::Process,
                backend: "nvml".into(),
                metrics_source: "nvml".into(),
                warnings: vec![],
            },
            mode: "process",
            pid: Some(1),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let snap = monitor(settings, source, None, stop, || Ok(Box::new(NullRenderer)))
            .await
            .unwrap()
            .expect("snapshot");
        assert_eq!(snap.ticks_observed, 20);
        assert_eq!(snap.schema_version, SCHEMA_VERSION);
        assert_eq!(snap.mfu.source, MfuSource::KernelBusy);
        assert!((snap.mfu.mfu_pct.unwrap() - 80.0).abs() < 0.5);
        assert!((snap.elapsed_secs - 38.0).abs() < 1e-9);
        assert!(snap.mfu_percentiles.is_some());
        let lines = |name: &str| {
            let text = std::fs::read_to_string(dir.path().join(name)).unwrap();
            text.lines().count()
        };
        assert_eq!(lines("snapshots.jsonl"), 21, "snapshots and session_end");
        assert_eq!(lines("raw.jsonl"), 21, "header and ticks");
    }
}
