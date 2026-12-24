//! Runs the analysis on live ticks.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tracing::info;

use calibrate_core::session::analyzer::Analyzer;

use crate::collectors::Tick;
use crate::gpu_specs::SpecDb;
use crate::session::state::{SessionSnapshot, SnapshotSender};

pub use calibrate_core::session::analyzer::SessionConfig;

/// Typestate markers for `MonitoringSession`.
pub mod state {
    pub struct Initializing;
    pub struct Sampling;
    pub struct Done;
}

/// Drives the sampling loop using a typestate machine:
/// `Initializing → Sampling → Done`.
pub struct MonitoringSession<S> {
    analyzer: Analyzer,
    snap_tx: SnapshotSender,
    stop: Arc<AtomicBool>,
    _phase: std::marker::PhantomData<S>,
}

impl MonitoringSession<state::Initializing> {
    pub fn new(
        cfg: SessionConfig,
        specs_db: SpecDb,
        snap_tx: SnapshotSender,
        stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            analyzer: Analyzer::new(cfg, specs_db),
            snap_tx,
            stop,
            _phase: std::marker::PhantomData,
        }
    }

    pub fn start(self) -> MonitoringSession<state::Sampling> {
        info!("monitoring session starting");
        MonitoringSession {
            analyzer: self.analyzer,
            snap_tx: self.snap_tx,
            stop: self.stop,
            _phase: std::marker::PhantomData,
        }
    }
}

impl MonitoringSession<state::Sampling> {
    /// Consume ticks until the collector stops or `stop` is set. Each tick
    /// passes through `on_tick` (recording) before analysis; every snapshot
    /// is sent to `stream` (lossless, for JSON output and recording) and
    /// published on the watch channel (latest-only, for exporters).
    pub async fn run(
        mut self,
        rx: flume::Receiver<Tick>,
        mut on_tick: impl FnMut(&Tick) + Send,
        stream: flume::Sender<SessionSnapshot>,
    ) -> MonitoringSession<state::Done> {
        loop {
            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            match tokio::time::timeout(Duration::from_millis(200), rx.recv_async()).await {
                Ok(Ok(tick)) => {
                    on_tick(&tick);
                    let snap = self.analyzer.ingest(tick);
                    let _ = stream.send(snap.clone());
                    let _ = self.snap_tx.send(Some(snap));
                }
                Ok(Err(_)) => {
                    info!("collector finished");
                    break;
                }
                Err(_) => {}
            }
        }
        MonitoringSession {
            analyzer: self.analyzer,
            snap_tx: self.snap_tx,
            stop: self.stop,
            _phase: std::marker::PhantomData,
        }
    }
}

impl MonitoringSession<state::Done> {
    pub fn final_snapshot(&self) -> Option<SessionSnapshot> {
        self.snap_tx.borrow().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectors::testing::{gpu, tick};
    use crate::collectors::GpuScope;
    use crate::metrics::mfu::MfuSource;
    use crate::session::state::{new_snapshot_channel, SCHEMA_VERSION};

    #[tokio::test]
    async fn session_produces_snapshots_and_ends_when_collector_closes() {
        let (snap_tx, _rx) = new_snapshot_channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = flume::bounded(64);
        let cfg = SessionConfig {
            mode: "process".into(),
            pid: Some(1),
            backend: "nvml".into(),
            metrics_source: "nvml".into(),
            scope: GpuScope::Process,
            hostname: "host".into(),
            cost_per_hour: None,
            target_mfu: None,
            warnings: vec![],
        };
        let session = MonitoringSession::new(cfg, SpecDb::builtin(), snap_tx, stop).start();
        let (stream_tx, stream_rx) = flume::unbounded();
        let handle = tokio::spawn(async move {
            let mut recorded = 0;
            let done = session.run(rx, |_| recorded += 1, stream_tx).await;
            (done.final_snapshot(), recorded)
        });
        for i in 0..20 {
            tx.send(tick(i * 2000, vec![gpu(0, 80.0)], Some(120.0)))
                .unwrap();
        }
        drop(tx);
        let (snap, recorded) = handle.await.unwrap();
        let snap = snap.expect("snapshot");
        assert_eq!(recorded, 20);
        assert_eq!(stream_rx.len(), 20, "every snapshot reaches the stream");
        assert_eq!(snap.ticks_observed, 20);
        assert_eq!(snap.schema_version, SCHEMA_VERSION);
        assert_eq!(snap.mfu.source, MfuSource::KernelBusy);
        assert!((snap.mfu.mfu_pct.unwrap() - 80.0).abs() < 0.5);
        assert!((snap.elapsed_secs - 38.0).abs() < 1e-9);
        assert!(snap.mfu_percentiles.is_some());
    }
}
