//! `calibrate load`.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use calibrate_core::load::{gpu, LoadReport, Workload, LOAD_VERSION};
use calibrate_core::report::Finding;
use calibrate_core::session::analyzer::SessionConfig;

use crate::cli::{GpuSelection, LoadApi, LoadArgs, LoadOutputFormat};
use crate::collectors::runner::RunnerInfo;
use crate::collectors::{now_ms, Tick};
use crate::load::client::{is_local, Client};
use crate::load::{level, server, Gpus};
use crate::output::load as output;

pub async fn run(args: LoadArgs) -> Result<()> {
    let mut levels = args.concurrency.clone();
    levels.sort_unstable();
    levels.dedup();
    allow_connections(levels.last().copied().unwrap_or_default());

    let workload = Workload {
        api: match args.api {
            LoadApi::Chat => "chat".into(),
            LoadApi::Completions => "completions".into(),
        },
        prompt_tokens: args.prompt_tokens,
        output_tokens: args.output_tokens,
    };
    let timeout = Duration::from_secs_f64(args.timeout);
    let mut client = Client::new(args.url.clone(), args.model, workload.clone(), timeout)?;
    let mut software = client.find_model().await?;
    eprintln!("Waiting for a first reply from {}...", client.model);
    let mut warnings = Vec::from_iter(client.warm_up().await?);
    let metrics = client.metrics().await.as_deref().and_then(server::read);
    if let Some(reading) = &metrics {
        software = reading.server;
    }

    let network_ms = client.network_ms().await;

    let gpus = match &args.gpus {
        Some(selection) => Some(Gpus::watch(selection.clone())?),
        // Without GPU readings the test is still worth running.
        None if is_local(&args.url) => Gpus::watch(GpuSelection::All).ok(),
        None => None,
    };

    let client = Arc::new(client);
    let started_ms = now_ms();
    let mut measured = Vec::new();
    let mut ticks: Vec<Vec<Tick>> = Vec::new();
    for (i, concurrency) in levels.iter().enumerate() {
        eprintln!(
            "Testing with {concurrency} at once ({} of {})...",
            i + 1,
            levels.len()
        );
        let (level, samples) = level(
            &client,
            *concurrency,
            args.output_tokens,
            args.duration,
            gpus.as_ref(),
            metrics.is_some(),
        )
        .await;
        let refused = level.answered() == 0;
        measured.push(level);
        ticks.push(samples);
        if refused {
            // More load will not help a server that answers nobody.
            break;
        }
    }

    let mut report = LoadReport {
        calibrate_load: LOAD_VERSION,
        calibrate_version: calibrate_core::VERSION.into(),
        started_ms,
        url: args.url.to_string(),
        model: client.model.clone(),
        server: software,
        workload,
        duration_secs: args.duration,
        network_ms,
        gpu_name: None,
        cost_per_hour: args.cost_per_hour,
        levels: measured,
        best_concurrency: None,
        finding: Finding::default(),
        warnings: Vec::new(),
    };
    let mut fault = None;
    if let Some(gpus) = &gpus {
        if args.gpus.is_none() {
            keep_serving_gpus(&mut ticks);
        }
        fault = add_gpus(&mut report, ticks, &gpus.info).await?;
        match &report.gpu_name {
            Some(_) => warnings.extend(gpus.info.warnings.clone()),
            None if gpus.info.backend != "none" => warnings.push(
                "The GPU of this machine was idle: the model runs on the CPU, or on another \
                 machine."
                    .into(),
            ),
            None => (),
        }
    }
    report.warnings = warnings;
    report.conclude(fault);

    // One line, like every other recording.
    let json = serde_json::to_string(&report)?;
    if let Some(path) = &args.save {
        std::fs::write(path, format!("{json}\n"))
            .with_context(|| format!("cannot write {}", path.display()))?;
        eprintln!("Results saved to {}", path.display());
    }
    match args.output {
        LoadOutputFormat::Terminal => print!("{}", output::terminal(&report)),
        LoadOutputFormat::Json => println!("{json}"),
    }
    if report.levels.iter().all(|l| l.answered() == 0) {
        bail!("no request was answered");
    }
    Ok(())
}

/// Leave out the GPUs that did nothing during the whole test.
fn keep_serving_gpus(ticks: &mut [Vec<Tick>]) {
    let serving = gpu::in_use(&ticks.concat());
    for tick in ticks.iter_mut().flatten() {
        tick.gpus.retain(|g| serving.contains(&g.index));
    }
}

/// Put the GPU readings into the report. Returns a hardware fault at the highest
/// level.
async fn add_gpus(
    report: &mut LoadReport,
    ticks: Vec<Vec<Tick>>,
    info: &RunnerInfo,
) -> Result<Option<Finding>> {
    for (level, ticks) in report.levels.iter_mut().zip(&ticks) {
        level.gpu = gpu::summarise(ticks);
    }
    let mut all = ticks.iter().flatten();
    let Some(gpus) = all.find(|t| !t.gpus.is_empty()).map(|t| &t.gpus) else {
        return Ok(None);
    };
    report.gpu_name = Some(match &gpus[..] {
        [one] => one.name.clone(),
        several => format!("{}× {}", several.len(), several[0].name),
    });
    let config = SessionConfig {
        mode: "device".into(),
        pid: None,
        backend: info.backend.clone(),
        metrics_source: info.metrics_source.clone(),
        scope: info.scope,
        hostname: String::new(),
        cost_per_hour: None,
        target_mfu: None,
        warnings: Vec::new(),
    };
    // Looks up clock speeds, which may touch the network.
    let specs = tokio::task::spawn_blocking(crate::gpu_specs::load)
        .await
        .context("GPU spec loading panicked")?;
    let top = ticks.last().map(Vec::as_slice).unwrap_or_default();
    Ok(gpu::hardware_fault(top, config, specs))
}

/// Every request at once needs a connection, and the usual limit on macOS is 256
/// open files.
fn allow_connections(needed: u32) {
    let needed = libc::rlim_t::from(needed) + 100;
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: plain calls on a struct that lives until both have returned.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0 && limit.rlim_cur < needed {
            limit.rlim_cur = needed.min(limit.rlim_max);
            libc::setrlimit(libc::RLIMIT_NOFILE, &limit);
        }
    }
}
