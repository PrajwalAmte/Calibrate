//! `calibrate watch`: attach to a running job, a set of GPUs or a recording.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use tokio::signal::unix::{signal, SignalKind};
use tracing::info;

use crate::cli::{OutputFormat, WatchArgs};
use crate::collectors::replay;
use crate::collectors::runner::Target;
use crate::output::json::JsonRenderer;
use crate::output::terminal::TerminalRenderer;
use crate::output::{NullRenderer, OutputRenderer};
use crate::process::{attach, discover};
use crate::session::monitor::{monitor, Settings, Source};

const DEFAULT_INTERVAL_SECS: f64 = 2.0;

pub async fn run(args: WatchArgs) -> Result<()> {
    let settings = Settings::resolve(args.monitor, DEFAULT_INTERVAL_SECS)?;
    if args.output == OutputFormat::Terminal && !std::io::stdout().is_terminal() {
        bail!("--output terminal needs an interactive terminal; use --output json or none");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let source = if let Some(path) = &args.replay {
        let speed = args.replay_speed.unwrap_or(0.0);
        let (ticks, info) = replay::spawn(path, speed, stop.clone())?;
        Source {
            ticks,
            info,
            mode: "replay",
            pid: None,
        }
    } else if let Some(gpus) = args.gpus {
        let (ticks, info) = settings.collect(Target::Devices(gpus), &stop)?;
        Source {
            ticks,
            info,
            mode: "device",
            pid: None,
        }
    } else {
        let pid = match args.pid {
            Some(pid) => pid,
            // Without a name this is `--auto`: clap requires one target.
            None => tokio::task::spawn_blocking(move || match args.process_name {
                Some(pattern) => discover::by_pattern(&pattern),
                None => discover::auto(),
            })
            .await
            .context("process discovery panicked")?
            .context("Failed to resolve target process")?,
        };
        let mut warnings = attach::attach(pid).context("Failed to attach to training process")?;
        let target = Target::Process {
            root: pid,
            include_children: !args.no_children,
            visible_gpu_fallback: false,
        };
        let (ticks, mut info) = settings.collect(target, &stop)?;
        warnings.append(&mut info.warnings);
        info.warnings = warnings;
        Source {
            ticks,
            info,
            mode: "process",
            pid: Some(pid),
        }
    };
    stop_on_signal(stop.clone());

    let duration = args.duration.map(Duration::from_secs_f64);
    let renderer = || -> Result<Box<dyn OutputRenderer>> {
        Ok(match args.output {
            OutputFormat::Terminal => {
                Box::new(TerminalRenderer::new().context("Failed to initialize terminal renderer")?)
            }
            OutputFormat::Json => Box::new(JsonRenderer),
            OutputFormat::None => Box::new(NullRenderer),
        })
    };
    monitor(settings, source, duration, stop, renderer).await?;
    Ok(())
}

/// End the session cleanly on Ctrl+C and on SIGTERM (Kubernetes, systemd).
fn stop_on_signal(stop: Arc<AtomicBool>) {
    tokio::spawn(async move {
        match signal(SignalKind::terminate()) {
            Ok(mut term) => tokio::select! {
                _ = tokio::signal::ctrl_c() => info!("SIGINT received — stopping"),
                _ = term.recv() => info!("SIGTERM received — stopping"),
            },
            Err(e) => {
                tracing::warn!("cannot install SIGTERM handler: {e}");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
}
