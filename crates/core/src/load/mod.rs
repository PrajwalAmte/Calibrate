//! The result of a load test on a model server: what `calibrate load` measures,
//! saves and explains.

pub mod finding;
pub mod gpu;

use serde::{Deserialize, Serialize};

use crate::report::Finding;

/// Version of the saved result. Adding a field does not change it.
pub const LOAD_VERSION: u32 = 1;

/// A level with fewer requests than this has no meaningful p95.
pub const ENOUGH_REQUESTS: usize = 20;
/// Share of the first token's time from which the network's part is worth a note.
const NOTABLE_NETWORK: f64 = 0.2;

/// The level to run at reaches this share of the best throughput.
const GOOD_SHARE: f64 = 0.95;

/// Pieces of the window whose spread shows how steady the throughput was.
const SLICES: usize = 10;

/// The software that serves the model. Decides which settings advice names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Server {
    #[serde(rename = "vllm")]
    Vllm,
    #[serde(rename = "sglang")]
    Sglang,
    #[serde(rename = "llama.cpp")]
    LlamaCpp,
    #[serde(rename = "ollama")]
    Ollama,
    #[default]
    #[serde(rename = "unknown", other)]
    Unknown,
}

impl Server {
    pub fn name(self) -> Option<&'static str> {
        match self {
            Self::Vllm => Some("vLLM"),
            Self::Sglang => Some("SGLang"),
            Self::LlamaCpp => Some("llama.cpp"),
            Self::Ollama => Some("Ollama"),
            Self::Unknown => None,
        }
    }
}

/// Time of one kind over the requests of a level, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Latency {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    /// 95% confidence interval of the median. Two runs whose intervals overlap
    /// may differ by chance alone.
    pub p50_low_ms: f64,
    pub p50_high_ms: f64,
}

impl Latency {
    /// `None` without samples.
    pub fn new(mut seconds: Vec<f64>) -> Option<Self> {
        seconds.sort_by(f64::total_cmp);
        let n = seconds.len() as f64;
        // The sample of a 1-based rank, which is moved to the nearest one there is.
        let at = |rank: f64| {
            seconds
                .get(rank.clamp(1.0, n) as usize - 1)
                .map(|s| s * 1e3)
        };
        if seconds.is_empty() {
            return None;
        }
        let spread = 0.98 * n.sqrt();
        Some(Self {
            p50_ms: at((n * 0.50).ceil())?,
            p95_ms: at((n * 0.95).ceil())?,
            p99_ms: at((n * 0.99).ceil())?,
            p50_low_ms: at((n / 2.0 - spread).floor())?,
            p50_high_ms: at((n / 2.0 + 1.0 + spread).ceil())?,
        })
    }
}

/// One request that was answered. Times are in seconds from any fixed moment.
#[derive(Debug, Clone, Default)]
pub struct Reply {
    pub sent: f64,
    /// When each piece of text arrived. A piece can hold several tokens.
    pub pieces: Vec<f64>,
    /// As counted by the server, if it says.
    pub prompt_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
}

impl Reply {
    fn tokens(&self) -> f64 {
        self.output_tokens
            .map_or(self.pieces.len() as f64, f64::from)
    }

    fn first_token(&self) -> Option<f64> {
        Some(self.pieces.first()? - self.sent)
    }

    fn total(&self) -> Option<f64> {
        Some(self.pieces.last()? - self.sent)
    }

    /// Mean time per token after the first piece. `None` if the text arrived in
    /// one or two pieces, which says nothing about the speed in between.
    fn per_token(&self) -> Option<f64> {
        let n = self.pieces.len();
        if n < 3 {
            return None;
        }
        let tokens_after_first = self.tokens() * (n - 1) as f64 / n as f64;
        Some((self.pieces[n - 1] - self.pieces[0]) / tokens_after_first)
    }
}

/// What the server said about itself during a level.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerUse {
    /// Mean number of requests being worked on, and waiting to be.
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    /// Highest share of the KV cache in use.
    pub kv_cache_pct: Option<f64>,
    /// Requests thrown out of a full KV cache, to be computed again.
    pub preemptions: Option<f64>,
}

/// What the GPUs of the server did during a level. Means over GPUs and time.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuUse {
    pub busy_pct: Option<f64>,
    pub tensor_active_pct: Option<f64>,
    pub dram_active_pct: Option<f64>,
    /// Per GPU.
    pub vram_used_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    pub power_w: Option<f64>,
}

/// Everything measured with one number of requests at once.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Level {
    pub concurrency: u32,
    /// Requests sent in the measured time, failed ones included.
    pub requests: usize,
    pub failed: usize,
    /// The most common reason for a failure.
    pub error: Option<String>,
    /// Means over the answered requests.
    pub prompt_tokens: Option<f64>,
    pub output_tokens: Option<f64>,
    pub ttft: Option<Latency>,
    /// Time per token after the first.
    pub itl: Option<Latency>,
    /// From sending the request to the last token.
    pub total: Option<Latency>,
    pub requests_per_sec: f64,
    pub tokens_per_sec: f64,
    /// 95% confidence interval of `tokens_per_sec`.
    pub tokens_per_sec_low: f64,
    pub tokens_per_sec_high: f64,
    pub usd_per_million_tokens: Option<f64>,
    pub gpu: Option<GpuUse>,
    pub server: Option<ServerUse>,
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0u32), |(sum, n), v| (sum + v, n + 1));
    (n > 0).then(|| sum / f64::from(n))
}

impl Level {
    /// Latency comes from the requests sent between `start` and `end`; throughput
    /// from every token that arrived in that time, whichever request it is from.
    /// `failures` are the reasons why requests sent in that time failed.
    pub fn new(
        concurrency: u32,
        (start, end): (f64, f64),
        replies: &[Reply],
        failures: &[String],
    ) -> Self {
        let sent: Vec<&Reply> = replies
            .iter()
            .filter(|r| (start..end).contains(&r.sent))
            .collect();
        let latency =
            |f: fn(&Reply) -> Option<f64>| Latency::new(sent.iter().filter_map(|r| f(r)).collect());

        let mut slices = [0.0; SLICES];
        let width = (end - start) / SLICES as f64;
        for reply in replies {
            let per_piece = reply.tokens() / reply.pieces.len().max(1) as f64;
            for at in reply.pieces.iter().filter(|at| (start..end).contains(at)) {
                slices[(((at - start) / width) as usize).min(SLICES - 1)] += per_piece / width;
            }
        }
        let rate = slices.iter().sum::<f64>() / SLICES as f64;
        let variance = slices.iter().map(|s| (s - rate).powi(2)).sum::<f64>() / (SLICES - 1) as f64;
        // 2.26: Student's t for 95% and ten slices.
        let error = 2.26 * (variance / SLICES as f64).sqrt();

        let reason = |f: &&String| failures.iter().filter(|g| g == f).count();
        Self {
            concurrency,
            requests: sent.len() + failures.len(),
            failed: failures.len(),
            error: failures.iter().max_by_key(reason).cloned(),
            prompt_tokens: mean(sent.iter().filter_map(|r| r.prompt_tokens).map(f64::from)),
            output_tokens: mean(sent.iter().map(|r| r.tokens())),
            ttft: latency(Reply::first_token),
            itl: latency(Reply::per_token),
            total: latency(Reply::total),
            requests_per_sec: sent.len() as f64 / (end - start),
            tokens_per_sec: rate,
            tokens_per_sec_low: (rate - error).max(0.0),
            tokens_per_sec_high: rate + error,
            ..Self::default()
        }
    }

    /// More than 1% of the requests failed, which is no coincidence.
    pub fn fails(&self) -> bool {
        self.failed * 100 > self.requests
    }

    pub fn answered(&self) -> usize {
        self.requests - self.failed
    }
}

/// What every request asked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Workload {
    /// "chat" or "completions".
    pub api: String,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReport {
    /// [`LOAD_VERSION`]. Also marks the file as a load test.
    pub calibrate_load: u32,
    pub calibrate_version: String,
    pub started_ms: u64,
    /// The server's address. Empty in a report, which is made to be shared.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub url: String,
    pub model: String,
    #[serde(default)]
    pub server: Server,
    pub workload: Workload,
    /// Measured time per level.
    pub duration_secs: f64,
    /// Time that connecting and the network add to every first token.
    #[serde(default)]
    pub network_ms: Option<f64>,
    /// `None` when the server's GPUs could not be read.
    pub gpu_name: Option<String>,
    pub cost_per_hour: Option<f64>,
    /// By rising concurrency.
    pub levels: Vec<Level>,
    /// The fewest requests at once that reach 95% of the best throughput, within the
    /// error of the measurement.
    pub best_concurrency: Option<u32>,
    pub finding: Finding,
    pub warnings: Vec<String>,
}

impl LoadReport {
    /// Fill in what follows from the measurements. `hardware` is a fault of the
    /// GPUs that slows the server at the highest level.
    pub fn conclude(&mut self, hardware: Option<Finding>) {
        for level in &mut self.levels {
            level.usd_per_million_tokens = self
                .cost_per_hour
                .filter(|_| level.tokens_per_sec > 0.0)
                .map(|cost| cost / 3600.0 / level.tokens_per_sec * 1e6);
        }
        let working = || {
            let answers = |l: &&Level| l.answered() > 0 && !l.fails();
            self.levels.iter().filter(answers)
        };
        let best = working().map(|l| l.tokens_per_sec).fold(0.0, f64::max);
        // A level that may well reach it counts: a little more throughput within the
        // noise is not worth the wait that more load brings.
        let may_reach = |l: &&Level| l.tokens_per_sec.max(l.tokens_per_sec_high);
        self.best_concurrency = working()
            .find(|l| may_reach(l) >= best * GOOD_SHARE)
            .map(|l| l.concurrency);
        self.finding = finding::explain(self, hardware);
        self.warnings.extend(self.cautions());
    }

    /// Reasons to read the figures with care.
    fn cautions(&self) -> Vec<String> {
        let mut out = Vec::new();
        let levels = |applies: &dyn Fn(&Level) -> bool| {
            let found = self.levels.iter().filter(|l| l.answered() > 0);
            let found: Vec<String> = found
                .filter(|l| applies(l))
                .map(|l| l.concurrency.to_string())
                .collect();
            (!found.is_empty()).then(|| found.join(", "))
        };
        if let Some(at) = levels(&|l| l.answered() < ENOUGH_REQUESTS) {
            out.push(format!(
                "Fewer than {ENOUGH_REQUESTS} requests were measured at {at} at once, so p95 is \
                 rough there. A longer --duration helps."
            ));
        }
        let first = self.levels.first().and_then(|l| l.ttft);
        if let (Some(network), Some(first)) = (self.network_ms, first) {
            if network >= first.p50_ms * NOTABLE_NETWORK {
                out.push(format!(
                    "Connecting and the network take about {network:.0} ms, which is part of \
                     every first token. Run calibrate near the server to leave that out."
                ));
            }
        }
        let wanted = f64::from(self.workload.output_tokens);
        // Only the server's own count tells how long a reply is.
        let ended_early = |l: &Level| {
            l.prompt_tokens.is_some() && l.output_tokens.is_some_and(|n| n < wanted * 0.9)
        };
        if let Some(at) = levels(&ended_early) {
            out.push(format!(
                "Replies ended before {wanted} tokens at {at} at once: this server does not \
                 support `ignore_eos`. Do not compare with runs whose replies are longer."
            ));
        }
        if let Some(at) = levels(&|l| l.itl.is_none()) {
            out.push(format!(
                "Replies arrived in one or two pieces at {at} at once, so the time per token is \
                 unknown and the first token looks late. A proxy may be holding them back."
            ));
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A steady reply: the first token after `wait`, then one every `gap`.
    pub fn reply(sent: f64, wait: f64, gap: f64, tokens: u32) -> Reply {
        Reply {
            sent,
            pieces: (0..tokens)
                .map(|i| sent + wait + gap * f64::from(i))
                .collect(),
            prompt_tokens: Some(500),
            output_tokens: Some(tokens),
        }
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= b.abs() * 0.01, "{a} is not {b}");
    }

    #[test]
    fn latency_comes_from_requests_sent_in_the_window() {
        let replies = [
            reply(0.0, 9.0, 0.01, 100), // before it
            reply(10.0, 0.2, 0.01, 100),
            reply(12.0, 0.4, 0.02, 100),
            reply(19.0, 0.6, 0.03, 100), // ends after it
            reply(20.0, 9.0, 0.01, 100), // too late
        ];
        let l = Level::new(2, (10.0, 20.0), &replies, &["HTTP 500".into()]);
        assert_eq!((l.requests, l.failed), (4, 1));
        close(l.ttft.unwrap().p50_ms, 400.0);
        close(l.itl.unwrap().p50_ms, 20.0);
        close(l.total.unwrap().p95_ms, 600.0 + 99.0 * 30.0);
        close(l.prompt_tokens.unwrap(), 500.0);
    }

    #[test]
    fn throughput_counts_tokens_that_arrive_in_the_window() {
        // Two workers, each always generating 100 tokens per second.
        let replies: Vec<Reply> = (0..40)
            .map(|i| reply(f64::from(i / 2), 0.01, 0.01, 100))
            .collect();
        let l = Level::new(2, (5.0, 15.0), &replies, &[]);
        close(l.tokens_per_sec, 200.0);
        assert!(l.tokens_per_sec_low <= l.tokens_per_sec);
        assert!(l.tokens_per_sec_high < 205.0, "steady: a narrow interval");
    }

    #[test]
    fn pieces_with_several_tokens_do_not_look_slow() {
        // 100 tokens in 10 pieces, 0.1 s apart: 10 ms per token.
        let mut r = reply(0.0, 0.5, 0.1, 10);
        r.output_tokens = Some(100);
        close(r.per_token().unwrap(), 0.01);
        r.pieces.truncate(1);
        assert_eq!(r.per_token(), None, "one piece says nothing about the pace");
        r.output_tokens = None;
        assert_eq!(r.tokens(), 1.0, "without the server's count, pieces");
    }

    #[test]
    fn the_median_interval_narrows_with_more_requests() {
        let of =
            |n: u32| Latency::new((1..=n).map(|i| f64::from(i) / f64::from(n)).collect()).unwrap();
        let (few, many) = (of(10), of(1000));
        close(many.p50_ms, 500.0);
        close(many.p95_ms, 950.0);
        assert!(few.p50_high_ms - few.p50_low_ms > 500.0);
        assert!(many.p50_high_ms - many.p50_low_ms < 70.0);
        let one = Latency::new(vec![0.25]).unwrap();
        assert_eq!((one.p50_low_ms, one.p99_ms), (250.0, 250.0));
        assert!(Latency::new(vec![]).is_none());
    }

    #[test]
    fn an_unknown_server_from_a_later_version_still_loads() {
        let of = |s: &str| serde_json::from_str::<Server>(s).unwrap();
        assert_eq!(of("\"llama.cpp\""), Server::LlamaCpp);
        assert_eq!(of("\"something new\""), Server::Unknown);
    }
}
