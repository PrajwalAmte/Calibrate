//! `calibrate run -- <command>`: start a training job and measure it.
//!
//! The job keeps the terminal. Python processes load the training hook
//! automatically (see `assets/run/sitecustomize.py`), calibrate collects in
//! the background, and the job's exit status becomes calibrate's.
//!
//! One rule matters more than any metric: monitoring must never break the
//! job. Everything that can fail is checked before the job starts; after that,
//! a monitoring error is reported and the job carries on.

use std::ffi::OsString;
use std::path::Path;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::process::{Child, Command};

use crate::cli::{OutputFormat, RunArgs, SyncMode, WatchArgs};
use crate::collectors::runner::{self, RunnerConfig, Target};
use crate::commands::report;
use crate::commands::watch::{self, Source, WatchSettings};
use crate::metrics::units::{fmt_hms, fmt_pct};
use crate::output::summary::SummaryReport;
use crate::output::OutputRenderer;
use crate::report::TraceOptions;
use crate::session::state::SessionSnapshot;
use crate::util::Throttle;

/// The training hook, carried in the binary so nothing needs installing.
const HOOK_FILES: &[(&str, &str)] = &[
    (
        "sitecustomize.py",
        include_str!("../../assets/run/sitecustomize.py"),
    ),
    (
        "calibrate_hook/__init__.py",
        include_str!("../../python/calibrate_hook/__init__.py"),
    ),
    (
        "calibrate_hook/_server.py",
        include_str!("../../python/calibrate_hook/_server.py"),
    ),
    (
        "calibrate_hook/_auto.py",
        include_str!("../../python/calibrate_hook/_auto.py"),
    ),
    (
        "calibrate_hook/integrations.py",
        include_str!("../../python/calibrate_hook/integrations.py"),
    ),
];

fn write_hook_files() -> Result<tempfile::TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("calibrate-run-")
        .tempdir()
        .context("creating a directory for the training hook")?;
    for (name, content) in HOOK_FILES {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, content).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(dir)
}

/// `PYTHONPATH` with the hook directory first.
fn python_path(hook: &Path, existing: Option<OsString>) -> Result<OsString> {
    let mut parts = vec![hook.to_path_buf()];
    if let Some(e) = existing.filter(|e| !e.is_empty()) {
        parts.extend(std::env::split_paths(&e));
    }
    std::env::join_paths(parts).context("building PYTHONPATH")
}

fn watch_args(args: &RunArgs) -> WatchArgs {
    let interval = args
        .interval
        .or(crate::config::get().file.watch.interval)
        .unwrap_or(1.0);
    WatchArgs {
        pid: None,
        process_name: None,
        auto: false,
        gpus: None,
        replay: None,
        replay_speed: None,
        no_children: false,
        cost_per_hour: args.cost_per_hour,
        interval: Some(interval),
        target_mfu: args.target_mfu,
        duration: None,
        output: OutputFormat::None,
        metrics_source: args.metrics_source,
        hook_dir: args.hook_dir.clone(),
        record: args.record.clone(),
        record_raw: args.record_raw.clone(),
        prometheus_listen: args.prometheus_listen.clone(),
        otlp_endpoint: args.otlp_endpoint.clone(),
        otlp_headers: args.otlp_headers.clone(),
    }
}

/// The script or program being run, without its arguments: reports are meant
/// to be shared, and arguments can hold tokens and private paths.
fn command_title(command: &[OsString]) -> String {
    let script = command
        .iter()
        .find(|a| a.to_string_lossy().ends_with(".py"))
        .unwrap_or(&command[0]);
    Path::new(script)
        .file_name()
        .unwrap_or(script)
        .to_string_lossy()
        .into_owned()
}

/// Exit status as a shell would report it.
fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}

pub async fn run(args: RunArgs) -> Result<()> {
    let mut wargs = watch_args(&args);
    let settings = watch::resolve_settings(&wargs)?;
    for path in [&args.record, &args.record_raw, &args.report]
        .into_iter()
        .flatten()
    {
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    }
    // A report is built from the recording; keep a temporary one if needed.
    let scratch = match (&args.report, &args.record) {
        (Some(_), None) => {
            let file = tempfile::NamedTempFile::new().context("creating a temporary recording")?;
            wargs.record = Some(file.path().to_path_buf());
            Some(file)
        }
        _ => None,
    };

    let program = &args.command[0];
    let mut command = Command::new(program);
    command.args(&args.command[1..]);
    let hook_files = if args.no_hook {
        None
    } else {
        let dir = write_hook_files()?;
        let sync = match args.sync {
            SyncMode::Step => "step",
            SyncMode::Phases => "phases",
        };
        command
            .env(
                "PYTHONPATH",
                python_path(dir.path(), std::env::var_os("PYTHONPATH"))?,
            )
            .env("CALIBRATE_HOOK_DIR", &settings.hook_dir)
            .env("CALIBRATE_RUN_SYNC", sync);
        Some(dir)
    };

    // Handlers go in before the job starts so no signal can slip past.
    let signals = Signals::new()?;
    let mut child = command
        .spawn()
        .with_context(|| format!("cannot start `{}`", program.to_string_lossy()))?;
    let pid = child.id().context("the command exited immediately")?;
    signals.forward_to(pid);
    eprintln!("[calibrate] started PID {pid} — live view from another terminal: calibrate watch --pid {pid}");

    let (status, measured) = tokio::join!(
        wait(&mut child),
        measure(&wargs, settings, pid, args.status_every)
    );
    drop(hook_files);
    match measured {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("[calibrate] the command finished before anything could be measured")
        }
        Err(e) => eprintln!("[calibrate] monitoring failed (the job was not affected): {e:#}"),
    }
    if let (Some(out), Some(recording)) = (&args.report, &wargs.record) {
        let title = format!("calibrate run — {}", command_title(&args.command));
        match report::write_html(recording, out, &title, TraceOptions::default()) {
            Ok(()) => eprintln!("[calibrate] report: {}", out.display()),
            Err(e) => {
                eprintln!("[calibrate] no report written: {e:#}");
                let _ = std::fs::remove_file(out);
            }
        }
    }
    drop(scratch);
    let code = exit_code(status?);
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

async fn wait(child: &mut Child) -> Result<ExitStatus> {
    child.wait().await.context("waiting for the command")
}

/// Monitor `pid` until it exits. Returns whether anything was measured.
async fn measure(
    args: &WatchArgs,
    settings: WatchSettings,
    pid: u32,
    status_every: f64,
) -> Result<bool> {
    let stop = Arc::new(AtomicBool::new(false));
    let (ticks, info) = runner::spawn(
        RunnerConfig {
            target: Target::Process {
                root: pid,
                include_children: true,
            },
            interval: settings.interval,
            metrics_source: settings.metrics_source,
            hook_dir: settings.hook_dir.clone(),
            visible_gpu_fallback: true,
        },
        stop.clone(),
    )?;
    let source = Source {
        ticks,
        info,
        mode: "process",
        pid: Some(pid),
        warnings: Vec::new(),
    };
    let every = (status_every > 0.0).then(|| Duration::from_secs_f64(status_every));
    let result = watch::monitor(args, settings, source, stop.clone(), || {
        Ok(Box::new(RunRenderer::new(every)))
    })
    .await;
    stop.store(true, Ordering::Relaxed);
    Ok(result?.is_some())
}

/// Status lines and the final summary, on stderr so the job's stdout is
/// untouched.
struct RunRenderer {
    status: Option<Throttle>,
}

impl RunRenderer {
    fn new(every: Option<Duration>) -> Self {
        Self {
            status: every.map(|e| Throttle::started_at(e, Instant::now())),
        }
    }
}

fn status_line(s: &SessionSnapshot) -> String {
    let bound = if s.mfu.upper_bound { "≤ " } else { "" };
    let mut line = format!(
        "[calibrate] {}  {} {bound}{}",
        fmt_hms(s.elapsed_secs),
        s.mfu.source.label(),
        fmt_pct(s.mfu.mfu_pct)
    );
    if let Some(st) = &s.steps {
        line.push_str(&format!("  step {:.0} ms", st.mean_ms));
        if let Some(t) = st.tokens_per_sec {
            line.push_str(&format!("  {t:.0} tok/s"));
        }
    }
    line.push_str(&format!("  — {}", s.recommendation.title));
    line
}

impl OutputRenderer for RunRenderer {
    fn render(&mut self, snapshot: &SessionSnapshot) {
        if let Some(t) = &mut self.status {
            if !t.try_fire(Instant::now()) {
                return;
            }
            eprintln!("{}", status_line(snapshot));
        }
    }

    fn finish(&mut self, snapshot: Option<&SessionSnapshot>) {
        if let Some(s) = snapshot {
            eprint!(
                "{}",
                SummaryReport::render_titled(s, "calibrate run — summary")
            );
            if s.steps.is_none() {
                eprintln!(
                    "  Note             : no training steps were reported, so these figures come \
                     from GPU counters only"
                );
            }
        }
    }
}

/// While the job runs, signals meant to stop it go to it, not to calibrate.
#[cfg(unix)]
struct Signals {
    interrupt: tokio::signal::unix::Signal,
    terminate: tokio::signal::unix::Signal,
    hangup: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Signals {
    fn new() -> Result<Self> {
        use tokio::signal::unix::{signal, SignalKind};
        Ok(Self {
            interrupt: signal(SignalKind::interrupt())?,
            terminate: signal(SignalKind::terminate())?,
            hangup: signal(SignalKind::hangup())?,
        })
    }

    fn forward_to(mut self, pid: u32) {
        tokio::spawn(async move {
            loop {
                let signal = tokio::select! {
                    // Ctrl+C in a terminal already reaches the whole process
                    // group; sending it again would look like a second press.
                    _ = self.interrupt.recv() => {
                        if in_foreground() {
                            continue;
                        }
                        libc::SIGINT
                    }
                    _ = self.terminate.recv() => libc::SIGTERM,
                    _ = self.hangup.recv() => libc::SIGHUP,
                };
                // SAFETY: kill(2) with a PID we spawned and a valid signal.
                unsafe {
                    libc::kill(pid as libc::pid_t, signal);
                }
            }
        });
    }
}

#[cfg(unix)]
fn in_foreground() -> bool {
    // SAFETY: both calls only read process state.
    unsafe { libc::tcgetpgrp(libc::STDIN_FILENO) == libc::getpgrp() }
}

#[cfg(not(unix))]
struct Signals;

#[cfg(not(unix))]
impl Signals {
    fn new() -> Result<Self> {
        Ok(Self)
    }
    fn forward_to(self, _pid: u32) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_files_are_complete() {
        let dir = write_hook_files().unwrap();
        assert!(dir.path().join("sitecustomize.py").is_file());
        assert!(dir.path().join("calibrate_hook/_auto.py").is_file());
    }

    #[test]
    fn report_titles_never_include_arguments() {
        let cmd = |a: &[&str]| a.iter().map(OsString::from).collect::<Vec<_>>();
        let torchrun = cmd(&[
            "torchrun",
            "--nproc-per-node=8",
            "/home/me/train.py",
            "--token=s3",
        ]);
        assert_eq!(command_title(&torchrun), "train.py");
        assert_eq!(
            command_title(&cmd(&["/opt/bin/trainer", "--key", "s3"])),
            "trainer"
        );
    }

    #[test]
    fn python_path_puts_the_hook_first_and_keeps_the_rest() {
        let hook = Path::new("/tmp/h");
        let joined = python_path(hook, Some("/a:/b".into())).unwrap();
        let parts: Vec<_> = std::env::split_paths(&joined).collect();
        assert_eq!(
            parts,
            [Path::new("/tmp/h"), Path::new("/a"), Path::new("/b")]
        );
        assert_eq!(python_path(hook, Some("".into())).unwrap(), "/tmp/h");
        assert_eq!(python_path(hook, None).unwrap(), "/tmp/h");
    }
}
