use std::path::PathBuf;

pub use calibrate_core::plan::{Availability, FinetuneMethod, OptimizerLib, QuantLevel};
use clap::{Parser, Subcommand};

const GLOBAL: &str = "Global options";
const TARGET: &str = "Target (exactly one)";
const EXPORT: &str = "Recording and exporting";

/// GPU training efficiency analyzer.
///
/// Attach to a running training job and see how efficiently it uses the GPU,
/// where time is being lost, and the single change most likely to help.
#[derive(Debug, Parser)]
#[command(
    name = "calibrate",
    version,
    about,
    long_about = None,
    arg_required_else_help = true,
)]
pub struct Cli {
    /// Config file. Default: `calibrate/config.toml` in the user's config directory.
    #[arg(long, global = true, value_name = "FILE", env = "CALIBRATE_CONFIG",
          help_heading = GLOBAL)]
    pub config: Option<PathBuf>,

    /// Never make network requests.
    #[arg(long, global = true, env = "CALIBRATE_OFFLINE", help_heading = GLOBAL,
          action = clap::ArgAction::SetTrue,
          value_parser = clap::builder::BoolishValueParser::new())]
    pub offline: bool,

    /// Format of log messages, which go to stderr.
    #[arg(long, global = true, value_enum, default_value = "text", help_heading = GLOBAL)]
    pub log_format: LogFormat,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LogFormat {
    Text,
    Json,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Start a training command and measure it, with no code changes.
    ///
    /// PyTorch scripts are instrumented automatically for measured step times
    /// and MFU; any other command is monitored through GPU counters. The job
    /// keeps its terminal, calibrate prints a summary when it ends, and the
    /// job's exit code is passed through.
    Run(RunArgs),
    /// Measure a job that is already running, or whole GPUs.
    Watch(WatchArgs),
    /// Turn a recorded session or load test into a self-contained HTML report.
    Report(ReportArgs),
    /// Compare two recorded sessions or load tests, and optionally fail on a slowdown.
    Compare(CompareArgs),
    /// Estimate the memory, time and cost of a fine-tuning run on cloud GPUs.
    ///
    /// Recommends the cheapest GPU that fits, at current prices from RunPod,
    /// Lambda and Vast.ai or at your own (`--prices-file`).
    Plan(PlanArgs),
    /// Save current cloud GPU prices to a file for `plan --prices-file`.
    Prices(PricesArgs),
    /// Compare the speed and memory of inference runtimes on one model.
    ///
    /// Measures latency (p50, p95, p99), throughput and peak memory for each
    /// runtime and batch size, and recommends one.
    Bench(BenchArgs),
    /// Load-test a running model server and find what limits it.
    ///
    /// Keeps a number of requests running at once on any server with an
    /// OpenAI-compatible API (vLLM, SGLang, llama.cpp, Ollama, ...). Measures the
    /// time to the first token, the time per token and the throughput, and names one
    /// cause and one fix. Only test servers that you may put under load.
    Load(LoadArgs),
    /// Check drivers, profiling support, process access, config and network.
    ///
    /// Every failed check comes with the steps to fix it.
    Diagnose,
    /// Print raw samples as JSON, to check collection on a new machine.
    Probe(ProbeArgs),
}

#[derive(Debug, clap::Args)]
pub struct PricesArgs {
    /// Providers to ask, comma-separated: runpod, lambda, vastai. Default: all.
    #[arg(long, value_name = "PROVIDERS", value_delimiter = ',')]
    pub providers: Option<Vec<String>>,

    /// Where to write the price list. Default: standard output.
    #[arg(short, long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}

/// Parse a finite number that passes `ok`; `rule` tells the user what does.
fn number(s: &str, rule: &str, ok: impl Fn(f64) -> bool) -> Result<f64, String> {
    s.parse()
        .ok()
        .filter(|v: &f64| v.is_finite() && ok(*v))
        .ok_or_else(|| format!("must be {rule}"))
}

fn interval(s: &str) -> Result<f64, String> {
    number(s, "between 0.1 and 3600 seconds", |v| {
        (0.1..=3600.0).contains(&v)
    })
}

fn positive(s: &str) -> Result<f64, String> {
    number(s, "a number above 0", |v| v > 0.0)
}

fn non_negative(s: &str) -> Result<f64, String> {
    number(s, "0 or more", |v| v >= 0.0)
}

fn fraction(s: &str) -> Result<f64, String> {
    number(s, "above 0 and at most 1, e.g. 0.38 for 38%", |v| {
        v > 0.0 && v <= 1.0
    })
}

fn percentage(s: &str) -> Result<f32, String> {
    number(s, "above 0 and at most 100", |v| v > 0.0 && v <= 100.0).map(|v| v as f32)
}

/// `--gpus all` or `--gpus 0,1,3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSelection {
    All,
    Indices(Vec<u32>),
}

fn gpu_selection(s: &str) -> Result<GpuSelection, String> {
    if s.eq_ignore_ascii_case("all") {
        return Ok(GpuSelection::All);
    }
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        out.push(
            part.parse::<u32>()
                .map_err(|_| format!("'{part}' is not a GPU index (use e.g. 0,1 or 'all')"))?,
        );
    }
    if out.is_empty() {
        return Err("expected 'all' or a comma-separated list of GPU indices".into());
    }
    out.sort_unstable();
    out.dedup();
    Ok(GpuSelection::Indices(out))
}

fn header(s: &str) -> Result<(String, String), String> {
    let (k, v) = s
        .split_once('=')
        .ok_or_else(|| format!("header must be KEY=VALUE (got '{s}')"))?;
    let k = k.trim();
    if k.is_empty() {
        return Err("header name must not be empty".into());
    }
    Ok((k.to_string(), v.trim().to_string()))
}

#[derive(Debug, clap::Args)]
#[command(group(clap::ArgGroup::new("probe_target").required(true).args(["pid", "gpus"])))]
pub struct ProbeArgs {
    /// Process ID of the job.
    #[arg(short, long, value_name = "PID")]
    pub pid: Option<u32>,

    /// GPUs instead of a process: `all`, or indices such as `0,1`.
    #[arg(long, value_name = "all|INDICES", value_parser = gpu_selection)]
    pub gpus: Option<GpuSelection>,

    /// Number of samples to print.
    #[arg(short = 'n', long, value_name = "COUNT", default_value = "5")]
    pub count: u32,

    /// Seconds between samples (0.1 to 3600).
    #[arg(short, long, value_name = "SECS", default_value = "2", value_parser = interval)]
    pub interval: f64,

    /// Where GPU utilization comes from (NVIDIA only).
    #[arg(long, value_enum, default_value = "auto")]
    pub metrics_source: MetricsSource,
}

#[derive(Debug, clap::Args)]
#[command(group(
    clap::ArgGroup::new("target")
        .required(true)
        .multiple(false)
        .args(["pid", "process_name", "auto", "gpus", "replay"])
))]
pub struct WatchArgs {
    /// Process ID of the job. Its child processes are included.
    #[arg(short, long, value_name = "PID", help_heading = TARGET)]
    pub pid: Option<u32>,

    /// Regular expression to find in the job's command line.
    ///
    /// When it matches a launcher such as torchrun and its ranks, the launcher
    /// is watched. When it matches unrelated processes, they are listed and
    /// calibrate exits.
    #[arg(short = 'n', long, value_name = "REGEX", help_heading = TARGET)]
    pub process_name: Option<String>,

    /// Find training jobs; asks which one if there are several.
    #[arg(short = 'a', long, help_heading = TARGET)]
    pub auto: bool,

    /// Whole GPUs, with no process: `all`, or indices such as `0,1`.
    ///
    /// For node agents, and for containers that cannot see the job's process ID.
    #[arg(long, value_name = "all|INDICES", value_parser = gpu_selection, help_heading = TARGET)]
    pub gpus: Option<GpuSelection>,

    /// A trace recorded with `--record-raw`.
    #[arg(long, value_name = "FILE", help_heading = TARGET)]
    pub replay: Option<PathBuf>,

    /// Speed of `--replay`: 1 is the original one, 0 (the default) as fast as possible.
    #[arg(long, value_name = "X", value_parser = non_negative,
          conflicts_with_all = ["pid", "process_name", "auto", "gpus"])]
    pub replay_speed: Option<f64>,

    /// Leave out the job's child processes.
    #[arg(long)]
    pub no_children: bool,

    /// Stop after this many seconds.
    #[arg(long, value_name = "SECS", value_parser = positive)]
    pub duration: Option<f64>,

    /// What to write to standard output.
    #[arg(short, long, value_enum, default_value = "terminal")]
    pub output: OutputFormat,

    #[command(flatten)]
    pub monitor: MonitorArgs,
}

/// Options shared by `watch` and `run`.
#[derive(Debug, Clone, clap::Args)]
pub struct MonitorArgs {
    /// Hourly cost of the GPUs in USD, to show what unused capacity costs.
    #[arg(short = 'c', long, value_name = "USD/HR", value_parser = non_negative)]
    pub cost_per_hour: Option<f64>,

    /// Seconds between samples (0.1 to 3600). Default: 2 for `watch`, 1 for `run`.
    #[arg(short, long, value_name = "SECS", value_parser = interval)]
    pub interval: Option<f64>,

    /// MFU to aim for, in percent. Default: 45, or less on GPUs that cannot reach it.
    #[arg(long, value_name = "PCT", value_parser = percentage)]
    pub target_mfu: Option<f32>,

    /// Where GPU utilization comes from (NVIDIA only). Default: auto.
    #[arg(long, value_enum)]
    pub metrics_source: Option<MetricsSource>,

    /// Directory of the training hook's sockets. Default: `/tmp`.
    #[arg(long, value_name = "DIR", env = "CALIBRATE_HOOK_DIR")]
    pub hook_dir: Option<PathBuf>,

    /// Write the analysis to this file, for `report` and `compare`.
    #[arg(long, value_name = "FILE", help_heading = EXPORT)]
    pub record: Option<PathBuf>,

    /// Write the raw samples to this file, for `watch --replay`.
    #[arg(long, value_name = "FILE", help_heading = EXPORT)]
    pub record_raw: Option<PathBuf>,

    /// Serve Prometheus metrics on this address, e.g. `0.0.0.0:9400`.
    #[arg(long, value_name = "ADDR", help_heading = EXPORT)]
    pub prometheus_listen: Option<String>,

    /// Push metrics to an OpenTelemetry collector, e.g. `http://otel-collector:4318`.
    #[arg(long, value_name = "URL", help_heading = EXPORT)]
    pub otlp_endpoint: Option<String>,

    /// Header to send to the collector, e.g. `Authorization=Bearer abc` (repeatable).
    #[arg(long = "otlp-header", value_name = "KEY=VALUE", value_parser = header,
          help_heading = EXPORT)]
    pub otlp_headers: Vec<(String, String)>,
}

#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// The training command, after `--`.
    #[arg(last = true, required = true, value_name = "COMMAND")]
    pub command: Vec<std::ffi::OsString>,

    /// Do not instrument Python; use GPU counters only.
    #[arg(long)]
    pub no_hook: bool,

    /// How often the hook waits for the GPU to finish, to time it exactly.
    #[arg(long, value_enum, default_value = "step")]
    pub sync: SyncMode,

    /// Seconds between status lines (0 = only the summary at the end).
    #[arg(long, value_name = "SECS", default_value = "60", value_parser = non_negative)]
    pub status_every: f64,

    /// Write an HTML report to this file when the job ends.
    #[arg(long, value_name = "FILE", help_heading = EXPORT)]
    pub report: Option<PathBuf>,

    #[command(flatten)]
    pub monitor: MonitorArgs,
}

#[derive(Debug, clap::Args)]
pub struct ReportArgs {
    /// A `--record`, `--record-raw` or `load --save` file.
    #[arg(value_name = "FILE")]
    pub input: PathBuf,

    /// Where to write the page. Default: the recording's name with `.html`.
    #[arg(short, long, value_name = "FILE")]
    pub output: Option<PathBuf>,

    /// Heading of the report.
    #[arg(long, value_name = "TEXT")]
    pub title: Option<String>,

    /// Hourly cost of the GPUs in USD (raw traces only).
    #[arg(short = 'c', long, value_name = "USD/HR", value_parser = non_negative)]
    pub cost_per_hour: Option<f64>,

    /// MFU to aim for, in percent (raw traces only).
    #[arg(long, value_name = "PCT", value_parser = percentage)]
    pub target_mfu: Option<f32>,
}

#[derive(Debug, clap::Args)]
pub struct CompareArgs {
    /// The run to compare against: a `--record`, `--record-raw` or `load --save` file.
    #[arg(value_name = "BASELINE")]
    pub baseline: PathBuf,

    /// The run to judge.
    #[arg(value_name = "CURRENT")]
    pub current: PathBuf,

    /// Exit with status 3 if throughput fell by more than this percentage.
    ///
    /// Throughput is samples per second, else tokens per second, else MFU. For load
    /// tests, latency and answered requests count too, at every level.
    #[arg(long, value_name = "PCT", value_parser = non_negative)]
    pub fail_on_regression: Option<f64>,

    /// What to write to standard output.
    #[arg(short, long, value_enum, default_value = "terminal")]
    pub output: CompareOutput,

    /// Hourly cost of the GPUs in USD (raw traces only).
    #[arg(short = 'c', long, value_name = "USD/HR", value_parser = non_negative)]
    pub cost_per_hour: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CompareOutput {
    Terminal,
    /// Table for pull-request comments and CI job summaries.
    Markdown,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SyncMode {
    /// Once per step: exact step time and data wait.
    Step,
    /// Also around the optimizer: times it separately, but slows training a little.
    Phases,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetricsSource {
    /// The first available: GPM, then DCGM, then NVML.
    Auto,
    /// Tensor-core activity from the driver (Hopper and newer).
    Gpm,
    /// Tensor-core activity from DCGM, through `dcgmi` (A100, H100, L4, ...).
    Dcgm,
    /// Busy time, on every GPU: only an upper bound on MFU.
    Nvml,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    /// Live dashboard. Press q, Esc or Ctrl+C to quit.
    Terminal,
    /// One JSON object per sample.
    Json,
    /// Nothing, for use with recording or exporting.
    None,
}

#[derive(Debug, clap::Args)]
pub struct BenchArgs {
    /// Model file (.onnx, .gguf, .pt, .safetensors) or Hugging Face model directory.
    #[arg(short, long, value_name = "PATH")]
    pub model: PathBuf,

    /// Runtimes to compare, comma-separated: transformers, torchscript, onnxruntime,
    /// tensorrt, llamacpp. Default: every installed one that can run the model.
    ///
    /// `metal-gemv` (macOS) times one synthetic matrix-vector product on the GPU
    /// instead of the model, and runs only when named.
    #[arg(short, long, value_name = "RUNTIMES", value_delimiter = ',')]
    pub runtimes: Option<Vec<String>>,

    /// Batch sizes, comma-separated.
    #[arg(short, long, value_name = "SIZES", value_delimiter = ',', default_values_t = vec![1u32, 8, 32],
          value_parser = clap::value_parser!(u32).range(1..))]
    pub batch_sizes: Vec<u32>,

    /// What the recommended configuration should be best at.
    #[arg(long, value_enum, default_value = "latency")]
    pub optimize_for: OptimizeFor,

    /// Timed runs per runtime and batch size.
    #[arg(long, value_name = "N", default_value = "100",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub iterations: u32,

    /// Runs before timing starts.
    #[arg(long, value_name = "N", default_value = "20")]
    pub warmup: u32,

    /// Seconds to measure throughput for.
    #[arg(long, value_name = "SECS", default_value = "5", value_parser = positive)]
    pub throughput_window: f64,

    /// Input dimensions without the batch, e.g. `3,224,224`. Default: from the model.
    #[arg(long, value_name = "DIMS", value_delimiter = ',',
          value_parser = clap::value_parser!(u32).range(1..))]
    pub input_shape: Option<Vec<u32>>,

    /// Tokens per sequence, for models that take tokens.
    #[arg(long, value_name = "TOKENS", default_value = "512",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub seq_len: u32,

    /// Stop a runtime that needs longer than this for one batch size.
    #[arg(long, value_name = "SECS", default_value = "600", value_parser = positive)]
    pub timeout: f64,

    /// What to write to standard output.
    #[arg(short, long, value_enum, default_value = "terminal")]
    pub output: BenchOutputFormat,

    /// Compare with a report saved earlier.
    #[arg(long, value_name = "FILE")]
    pub compare: Option<PathBuf>,

    /// Save the report as JSON, for `--compare`.
    #[arg(long, value_name = "FILE")]
    pub save: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OptimizeFor {
    /// Lowest p99 latency, for interactive use.
    Latency,
    /// Most requests per second, for batch jobs.
    Throughput,
    /// Lowest peak memory, for small GPUs.
    Memory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BenchOutputFormat {
    /// Table and recommendation.
    Terminal,
    /// Everything, as `--save` writes it.
    Json,
    /// Table to paste or commit.
    Markdown,
}

/// The address of an API, without a trailing slash.
fn base_url(s: &str) -> Result<reqwest::Url, String> {
    let url: reqwest::Url = s.parse().map_err(|e| format!("{e}"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("must start with http:// or https://".into());
    }
    let extras = [url.query(), url.fragment(), url.password()];
    if !url.username().is_empty() || extras.iter().any(Option::is_some) {
        return Err("must be a plain address such as http://localhost:8000/v1".into());
    }
    let path = match url.path().trim_end_matches('/') {
        "" => "/v1".to_string(),
        path => path.to_string(),
    };
    let mut url = url;
    url.set_path(&path);
    Ok(url)
}

#[derive(Debug, clap::Args)]
pub struct LoadArgs {
    /// Address of the server's API, e.g. `http://localhost:8000/v1`.
    ///
    /// If the server needs an API key, put it in the CALIBRATE_API_KEY environment
    /// variable.
    #[arg(short, long, value_name = "URL", value_parser = base_url)]
    pub url: reqwest::Url,

    /// Model to ask for. Default: the one the server serves.
    #[arg(
        short,
        long,
        value_name = "NAME",
        default_value = "",
        hide_default_value = true
    )]
    pub model: String,

    /// Numbers of requests to keep running at once, comma-separated. Each is
    /// measured by itself.
    #[arg(long, value_name = "LEVELS", value_delimiter = ',', default_values_t = vec![1u32, 8, 32],
          value_parser = clap::value_parser!(u32).range(1..=10_000))]
    pub concurrency: Vec<u32>,

    /// Length of each prompt. Prompts are random words, never the same twice.
    #[arg(long, value_name = "TOKENS", default_value = "512",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub prompt_tokens: u32,

    /// Length of each reply.
    #[arg(long, value_name = "TOKENS", default_value = "128",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub output_tokens: u32,

    /// Seconds to measure each level for.
    #[arg(long, value_name = "SECS", default_value = "30", value_parser = positive)]
    pub duration: f64,

    /// Which of the server's APIs to use.
    #[arg(long, value_enum, default_value = "chat")]
    pub api: LoadApi,

    /// GPUs of this machine that serve the model: `all`, or indices such as `0,1`.
    /// Default: those that are busy during the test, if the server is local.
    #[arg(long, value_name = "all|INDICES", value_parser = gpu_selection)]
    pub gpus: Option<GpuSelection>,

    /// Hourly cost of the server in USD, to show the cost per million tokens.
    #[arg(short = 'c', long, value_name = "USD/HR", value_parser = non_negative)]
    pub cost_per_hour: Option<f64>,

    /// Count a request as failed when it takes longer than this.
    #[arg(long, value_name = "SECS", default_value = "300", value_parser = positive)]
    pub timeout: f64,

    /// Save the result as JSON, for `report` and `compare`.
    #[arg(long, value_name = "FILE")]
    pub save: Option<PathBuf>,

    /// What to write to standard output.
    #[arg(short, long, value_enum, default_value = "terminal")]
    pub output: LoadOutputFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LoadApi {
    /// `/chat/completions`, which every server has.
    Chat,
    /// `/completions`, for models without a chat template.
    Completions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LoadOutputFormat {
    /// Table and finding.
    Terminal,
    /// Everything, as `--save` writes it.
    Json,
}

#[derive(Debug, clap::Args)]
pub struct PlanArgs {
    /// Hugging Face model, e.g. `meta-llama/Llama-3.1-8B`, or a local directory
    /// with its config.json.
    #[arg(short, long, value_name = "ID|PATH")]
    pub model: String,

    /// Parameters in billions, e.g. `7.6`. Default: looked up.
    #[arg(long, value_name = "BILLIONS", value_parser = positive)]
    pub params_b: Option<f64>,

    /// Fine-tuning method.
    #[arg(long, value_enum, default_value = "lora")]
    pub method: FinetuneMethod,

    /// Memory-saving library.
    #[arg(long, value_enum, default_value = "none")]
    pub optimizer: OptimizerLib,

    /// Precision of the base weights (always 4-bit with QLoRA).
    #[arg(long, value_enum, default_value = "none")]
    pub quantization: QuantLevel,

    /// Training examples. Needed for time and cost.
    #[arg(long, value_name = "ROWS", value_parser = clap::value_parser!(u64).range(1..))]
    pub dataset_rows: Option<u64>,

    /// Tokens per training example, padding included. Default: 2048.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub seq_len: Option<u32>,

    /// Examples per GPU in one forward pass.
    #[arg(long, value_name = "N", default_value = "1",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub batch_size: u32,

    /// Passes over the dataset.
    #[arg(long, value_name = "N", default_value = "1",
          value_parser = clap::value_parser!(u32).range(1..))]
    pub epochs: u32,

    /// Most to spend, in USD. Listings above it are marked and never recommended.
    #[arg(long, value_name = "USD", value_parser = positive)]
    pub budget: Option<f64>,

    /// Which listings to show.
    #[arg(long, value_enum, default_value = "flexible")]
    pub availability: Availability,

    /// Providers to ask, comma-separated: runpod, lambda, vastai. Default: all.
    #[arg(long, value_name = "PROVIDERS", value_delimiter = ',')]
    pub providers: Option<Vec<String>>,

    /// Take prices from this JSON file instead of the providers.
    #[arg(long, value_name = "FILE")]
    pub prices_file: Option<PathBuf>,

    /// Fetch prices again instead of using cached ones.
    #[arg(long)]
    pub refresh_prices: bool,

    /// Share of the GPU's peak the job will use, e.g. `0.38`. Default: 0.30.
    ///
    /// Best taken from `calibrate watch` on a similar job.
    #[arg(long, value_name = "0.0–1.0", value_parser = fraction)]
    pub mfu: Option<f64>,

    /// What to write to standard output.
    #[arg(short, long, value_enum, default_value = "terminal")]
    pub output: PlanOutputFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PlanOutputFormat {
    /// Memory estimate and ranked prices.
    Terminal,
    /// Everything, including the memory breakdown and every listing.
    Json,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        let mut full = vec!["calibrate"];
        full.extend_from_slice(args);
        Cli::try_parse_from(full)
    }

    fn watch(args: &[&str]) -> WatchArgs {
        let mut full = vec!["watch"];
        full.extend_from_slice(args);
        match parse(&full).expect("should parse").command {
            Commands::Watch(w) => w,
            other => panic!("expected watch, got {other:?}"),
        }
    }

    #[test]
    fn clap_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn readme_watch_example_parses() {
        let w = watch(&["--pid", "38291", "--cost-per-hour", "0.34"]);
        assert_eq!(w.pid, Some(38291));
        assert_eq!(w.monitor.cost_per_hour, Some(0.34));
    }

    #[test]
    fn pid_combines_with_every_option() {
        let w = watch(&[
            "--pid",
            "1",
            "--interval",
            "0.5",
            "--output",
            "json",
            "--cost-per-hour",
            "2.5",
            "--target-mfu",
            "50",
            "--duration",
            "10",
            "--metrics-source",
            "nvml",
            "--prometheus-listen",
            "127.0.0.1:9400",
            "--record",
            "out.jsonl",
        ]);
        assert_eq!(w.monitor.interval, Some(0.5));
        assert_eq!(w.output, OutputFormat::Json);
        assert_eq!(w.monitor.metrics_source, Some(MetricsSource::Nvml));
    }

    #[test]
    fn process_name_and_auto_combine_with_options() {
        let w = watch(&["--process-name", "train\\.py", "-i", "1", "-o", "json"]);
        assert_eq!(w.process_name.as_deref(), Some("train\\.py"));
        let w = watch(&["--auto", "--cost-per-hour", "1"]);
        assert!(w.auto);
    }

    #[test]
    fn watch_requires_a_target() {
        let err = parse(&["watch", "--interval", "1"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn watch_rejects_two_targets() {
        let err = parse(&["watch", "--pid", "1", "--auto"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn interval_is_validated() {
        for bad in ["0", "-1", "0.01", "nan", "inf", "99999", "abc"] {
            assert!(
                parse(&["watch", "--pid", "1", "--interval", bad]).is_err(),
                "interval {bad} should be rejected"
            );
        }
        assert!(parse(&["watch", "--pid", "1", "--interval", "0.1"]).is_ok());
    }

    #[test]
    fn gpus_selection_parses() {
        assert_eq!(watch(&["--gpus", "all"]).gpus, Some(GpuSelection::All));
        assert_eq!(
            watch(&["--gpus", "3,1,1"]).gpus,
            Some(GpuSelection::Indices(vec![1, 3]))
        );
        assert!(parse(&["watch", "--gpus", "x"]).is_err());
    }

    #[test]
    fn replay_speed_requires_replay() {
        assert!(parse(&["watch", "--pid", "1", "--replay-speed", "2"]).is_err());
        let w = watch(&["--replay", "t.jsonl", "--replay-speed", "2"]);
        assert_eq!(w.replay_speed, Some(2.0));
    }

    #[test]
    fn otlp_headers_parse() {
        let w = watch(&[
            "--gpus",
            "all",
            "--otlp-endpoint",
            "http://c:4318",
            "--otlp-header",
            "Authorization=Bearer x",
        ]);
        assert_eq!(
            w.monitor.otlp_headers,
            vec![("Authorization".to_string(), "Bearer x".to_string())]
        );
    }

    #[test]
    fn global_flags_work_after_subcommand() {
        let cli = parse(&["plan", "--model", "x", "--params-b", "7", "--offline"]).unwrap();
        assert!(cli.offline);
    }

    #[test]
    fn offline_env_accepts_common_spellings() {
        for (v, expected) in [
            ("1", true),
            ("yes", true),
            ("true", true),
            ("0", false),
            ("no", false),
        ] {
            std::env::set_var("CALIBRATE_OFFLINE", v);
            let cli = parse(&["diagnose"]).unwrap();
            std::env::remove_var("CALIBRATE_OFFLINE");
            assert_eq!(cli.offline, expected, "CALIBRATE_OFFLINE={v}");
        }
    }

    #[test]
    fn plan_validates_numbers() {
        assert!(parse(&["plan", "-m", "x", "--mfu", "1.5"]).is_err());
        assert!(parse(&["plan", "-m", "x", "--mfu", "0"]).is_err());
        assert!(parse(&["plan", "-m", "x", "--batch-size", "0"]).is_err());
        assert!(parse(&["plan", "-m", "x", "--seq-len", "0"]).is_err());
        assert!(parse(&["plan", "-m", "x", "--mfu", "0.38", "--seq-len", "4096"]).is_ok());
    }

    #[test]
    fn bench_rejects_zero_batch_and_iterations() {
        assert!(parse(&["bench", "-m", "a.onnx", "-b", "0"]).is_err());
        assert!(parse(&["bench", "-m", "a.onnx", "--iterations", "0"]).is_err());
        assert!(parse(&["bench", "-m", "a.onnx", "--timeout", "30"]).is_ok());
    }

    #[test]
    fn run_takes_a_command_after_double_dash() {
        let cli = parse(&["run", "-c", "2", "--", "python", "train.py", "--lr", "3e-4"]).unwrap();
        let Commands::Run(r) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(r.monitor.cost_per_hour, Some(2.0));
        assert_eq!(r.command, ["python", "train.py", "--lr", "3e-4"]);
        assert!(parse(&["run"]).is_err());
        assert!(parse(&["run", "--sync", "none", "--", "x"]).is_err());
    }

    #[test]
    fn probe_accepts_pid_or_gpus() {
        assert!(parse(&["probe", "--pid", "1"]).is_ok());
        assert!(parse(&["probe", "--gpus", "0"]).is_ok());
        assert!(parse(&["probe"]).is_err());
    }
}
