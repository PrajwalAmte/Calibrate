//! A load test: keeps a fixed number of requests running on a model server and
//! measures the replies, the GPUs and the server's own figures meanwhile.

pub mod client;
pub mod server;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use calibrate_core::load::{Level, Reply};
use tokio::task::JoinSet;

use crate::cli::{GpuSelection, MetricsSource};
use crate::collectors::runner::{self, RunnerConfig, RunnerInfo, Target};
use crate::collectors::{hook, now_ms, Tick};
use client::{Client, Failure};
use server::Reading;

const GPU_INTERVAL: Duration = Duration::from_secs(1);
const SERVER_INTERVAL: Duration = Duration::from_millis(500);
/// Pause after a failed request, so that a broken server is not flooded.
const AFTER_FAILURE: Duration = Duration::from_secs(1);

/// The GPUs of this machine, sampled until this is dropped.
pub struct Gpus {
    ticks: flume::Receiver<Tick>,
    pub info: RunnerInfo,
    stop: Arc<AtomicBool>,
}

impl Gpus {
    pub fn watch(selection: GpuSelection) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let config = RunnerConfig {
            target: Target::Devices(selection),
            interval: GPU_INTERVAL,
            metrics_source: MetricsSource::Auto,
            hook_dir: hook::default_dir(),
        };
        let (ticks, info) = runner::spawn(config, stop.clone())?;
        Ok(Self { ticks, info, stop })
    }
}

impl Drop for Gpus {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A finished request.
struct Done {
    worker: usize,
    /// The first request of its worker.
    first: bool,
    sent: f64,
    finished: f64,
    result: Result<Reply, Failure>,
}

/// Send requests one after another, for ever.
///
/// The first one asks for a shorter reply, a different length for each worker:
/// workers that start together would otherwise stay in step, and the server would
/// get all its new prompts at the same moments, unlike in real use.
async fn work(
    client: Arc<Client>,
    worker: usize,
    workers: usize,
    output_tokens: u32,
    done: flume::Sender<Done>,
) {
    let share = (worker + 1) as f64 / workers as f64;
    let mut tokens = (f64::from(output_tokens) * share).ceil() as u32;
    let mut first = true;
    loop {
        let sent = client.epoch.elapsed().as_secs_f64();
        let result = client.ask(tokens).await;
        let failed = result.is_err();
        let message = Done {
            worker,
            first,
            sent,
            finished: client.epoch.elapsed().as_secs_f64(),
            result,
        };
        if done.send(message).is_err() {
            return;
        }
        if failed {
            tokio::time::sleep(AFTER_FAILURE).await;
        }
        (first, tokens) = (false, output_tokens);
    }
}

/// Reads the server's figures until it is aborted. Each comes with its time.
async fn poll_server(client: Arc<Client>, readings: flume::Sender<(f64, Reading)>) {
    let mut every = tokio::time::interval(SERVER_INTERVAL);
    every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        every.tick().await;
        let page = client.metrics().await;
        if let Some(reading) = page.as_deref().and_then(server::read) {
            let now = client.epoch.elapsed().as_secs_f64();
            if readings.send((now, reading)).is_err() {
                return;
            }
        }
    }
}

/// Keep `concurrency` requests running and measure for `duration` seconds.
///
/// Time counts from when every worker has finished its first request. The load
/// goes on until every request sent in that time is finished, so that the last
/// ones do not run on an emptier server; what is still running then is cut off.
pub async fn level(
    client: &Arc<Client>,
    concurrency: u32,
    output_tokens: u32,
    duration: f64,
    gpus: Option<&Gpus>,
    has_metrics: bool,
) -> (Level, Vec<Tick>) {
    let workers = concurrency as usize;
    let (done_tx, done) = flume::unbounded();
    let (reading_tx, readings) = flume::unbounded();
    // Dropping the set at the end stops all of them.
    let mut tasks = JoinSet::new();
    for worker in 0..workers {
        let client = client.clone();
        tasks.spawn(work(
            client,
            worker,
            workers,
            output_tokens,
            done_tx.clone(),
        ));
    }
    if has_metrics {
        tasks.spawn(poll_server(client.clone(), reading_tx));
    }

    let mut started = 0;
    let mut start = f64::INFINITY;
    let mut past_end = vec![false; workers];
    let mut replies = Vec::new();
    let mut failures: Vec<(f64, String)> = Vec::new();
    let mut ticks: Vec<Tick> = Vec::new();
    while past_end.contains(&false) {
        let request = tokio::select! {
            Ok(request) = done.recv_async() => request,
            Ok(tick) = async { gpus.expect("checked").ticks.recv_async().await }, if gpus.is_some() => {
                ticks.push(tick);
                continue;
            }
        };
        match request.result {
            Ok(reply) if !request.first => replies.push(reply),
            Ok(_) => (),
            Err(f) => failures.push((request.sent, f.reason)),
        }
        if request.first {
            started += 1;
            if started == workers {
                start = request.finished;
            }
            if failures.len() == workers {
                // Nobody got through, so there is nothing to measure.
                let reasons: Vec<String> = failures.into_iter().map(|(_, r)| r).collect();
                return (Level::new(concurrency, (0.0, 1.0), &[], &reasons), vec![]);
            }
        } else if request.finished >= start + duration {
            past_end[request.worker] = true;
        }
    }
    drop(tasks);

    let window = start..start + duration;
    let failures: Vec<String> = failures
        .into_iter()
        .filter(|(sent, _)| window.contains(sent))
        .map(|(_, reason)| reason)
        .collect();
    let readings: Vec<Reading> = readings
        .try_iter()
        .filter(|(at, _)| window.contains(at))
        .map(|(_, reading)| reading)
        .collect();
    let epoch_ms = now_ms() as f64 - client.epoch.elapsed().as_secs_f64() * 1e3;
    ticks.retain(|t| window.contains(&((t.timestamp_ms as f64 - epoch_ms) / 1e3)));

    let mut level = Level::new(concurrency, (window.start, window.end), &replies, &failures);
    level.server = server::summarise(&readings);
    (level, ticks)
}
