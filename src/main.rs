use anyhow::Result;
use clap::Parser;

mod bench;
mod cli;
mod collectors;
mod commands;
mod config;
mod error;
mod export;
mod gpu_specs;
mod load;
mod metrics;
mod net;
mod output;
mod plan;
mod process;
mod report;
mod session;
mod util;

use cli::{Cli, Commands, LogFormat};

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Diagnostics go to stderr so stdout stays machine-readable.
    // The HTTP library warns about connections that calibrate reports itself.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,hyper_util=error"));
    use std::io::IsTerminal;
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr);
    match cli.log_format {
        LogFormat::Json => builder.json().init(),
        LogFormat::Text => builder.init(),
    }

    let file = config::ConfigFile::load(cli.config.as_deref())?;
    config::init(config::Settings::resolve(file, cli.offline));

    match cli.command {
        Commands::Diagnose => commands::diagnose::run().await,
        Commands::Watch(args) => commands::watch::run(args).await,
        Commands::Run(args) => commands::run::run(args).await,
        Commands::Report(args) => commands::report::run_report(args).await,
        Commands::Compare(args) => commands::report::run_compare(args).await,
        Commands::Probe(args) => commands::probe::run(args).await,
        Commands::Bench(args) => commands::bench::run(args).await,
        Commands::Load(args) => commands::load::run(args).await,
        Commands::Plan(args) => commands::plan::run(args).await,
        Commands::Prices(args) => commands::prices::run(args).await,
    }
}
