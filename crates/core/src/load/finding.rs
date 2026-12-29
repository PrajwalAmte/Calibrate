//! Names the one thing that limits a model server, from how it behaves as the
//! load rises.

use super::{Level, LoadReport, Server};
use crate::metrics::breakdown::is_memory_bound;
use crate::report::Finding;

/// From here on a KV cache has no room for another request.
const CACHE_FULL_PCT: f64 = 95.0;
/// Share of requests waiting in line that shows a queue.
const QUEUED_SHARE: f64 = 0.1;
/// Throughput that rises by more than this still scales.
const STILL_RISING: f64 = 1.1;
/// A GPU less busy than this under full load waits for something else.
const GPU_WAITS_PCT: f64 = 60.0;

fn finding(title: String, action: String) -> Finding {
    Finding { title, action }
}

/// The first cause that applies, most certain first.
pub fn explain(report: &LoadReport, hardware: Option<Finding>) -> Finding {
    let levels = &report.levels;
    let network = report.network_ms.unwrap_or(0.0);
    let Some(top) = levels.last() else {
        return Finding::default();
    };
    if let Some(l) = levels.iter().find(|l| l.fails()) {
        return failures(l);
    }
    hardware
        .or_else(|| levels.iter().find_map(|l| full_cache(l, report.server)))
        .or_else(|| {
            levels
                .iter()
                .find_map(|l| reading_prompts(network, &levels[0], l))
        })
        .or_else(|| {
            levels
                .iter()
                .find_map(|l| queue(&levels[0], l, report.server))
        })
        .unwrap_or_else(|| match &levels[..] {
            [_] => finding(
                "One level does not show a limit".into(),
                "Test several, such as `--concurrency 1,8,32`, to see how far this server \
                 scales and what stops it."
                    .into(),
            ),
            [.., before, _] if top.tokens_per_sec > before.tokens_per_sec * STILL_RISING => {
                still_rising(before, top)
            }
            _ => saturated(report, top),
        })
}

fn failures(l: &Level) -> Finding {
    let reason = l.error.as_deref().unwrap_or("no reason given");
    if l.answered() == 0 {
        return finding(
            format!("Every request fails with {} at once", l.concurrency),
            format!("The reason: {reason}. The server's log may say more."),
        );
    }
    finding(
        format!("Requests fail with {} at once", l.concurrency),
        format!(
            "{} of {} failed: {reason}. The figures of this level describe only the requests \
             that got through. Look in the server's log for the reason, or keep fewer requests \
             running at once.",
            l.failed, l.requests
        ),
    )
}

fn full_cache(l: &Level, server: Server) -> Option<Finding> {
    let s = l.server.as_ref()?;
    let full = s.kv_cache_pct? >= CACHE_FULL_PCT;
    let held_up = s.waiting.is_some_and(|w| w >= 1.0) || s.preemptions.is_some_and(|p| p > 0.0);
    if !full || !held_up {
        return None;
    }
    let more_room = match server {
        Server::Vllm => "raise `--gpu-memory-utilization` if the GPU has memory to spare, lower `--max-model-len`,",
        Server::Sglang => "raise `--mem-fraction-static` if the GPU has memory to spare,",
        _ => "give the server more GPU memory if there is any to spare,",
    };
    Some(finding(
        format!("The KV cache is full with {} at once", l.concurrency),
        format!(
            "Requests wait because the GPU memory that holds the running conversations is used \
             up. To make room, {more_room} use quantized weights, or add a GPU. Shorter prompts \
             and replies also need less of it."
        ),
    ))
}

/// Prompts are read almost one after another, so the time one takes at low load
/// tells how much of the server's time reading takes at high load.
fn reading_prompts(network: f64, base: &Level, l: &Level) -> Option<Finding> {
    let (alone, per_token) = (base.ttft?.p50_ms - network, base.itl?.p50_ms);
    // With short prompts the first token's time is overhead, not reading.
    if base.concurrency != 1 || alone < per_token * 10.0 {
        return None;
    }
    let share = l.requests_per_sec * alone / 1e3;
    if share < 0.8 || l.ttft?.p50_ms - network < alone * 2.0 {
        return None;
    }
    Some(finding(
        format!(
            "Reading prompts keeps the server busy with {} at once",
            l.concurrency
        ),
        format!(
            "One prompt of {:.0} tokens takes {alone:.0} ms to read, and {:.1} arrive per second. \
             If your prompts begin alike, make sure the server's prefix cache is on: this test \
             sends a different prompt every time and never benefits from it. Otherwise shorten \
             the prompts or add a GPU.",
            base.prompt_tokens.unwrap_or_default(),
            l.requests_per_sec
        ),
    ))
}

fn queue(base: &Level, l: &Level, server: Server) -> Option<Finding> {
    let at_once = f64::from(l.concurrency);
    let running = match l.server.as_ref().and_then(|s| s.waiting) {
        Some(waiting) if waiting >= (at_once * QUEUED_SHARE).max(1.0) => {
            l.server.as_ref()?.running.unwrap_or(at_once - waiting)
        }
        Some(_) => return None,
        // The server does not say, but its replies do: requests that spend much of
        // their time before the first token, unlike at low load, stand in line.
        None => {
            let (first, total) = (l.ttft?.p50_ms, l.total?.p50_ms);
            let waits = first / total;
            if waits < 0.3 || first < base.ttft?.p50_ms * 3.0 {
                return None;
            }
            at_once * (1.0 - waits)
        }
    };
    let setting = match server {
        Server::Vllm => "`--max-num-seqs`",
        Server::Sglang => "`--max-running-requests`",
        Server::LlamaCpp => "`--parallel` (and `--ctx-size` with it)",
        Server::Ollama => "`OLLAMA_NUM_PARALLEL`",
        Server::Unknown => {
            "its limit (`--max-num-seqs` in vLLM, `--parallel` in llama.cpp, \
             `OLLAMA_NUM_PARALLEL` for Ollama)"
        }
    };
    Some(finding(
        format!("Requests wait in line with {} at once", l.concurrency),
        format!(
            "The server works on about {:.0} at a time and the others wait, which delays their \
             first token. If GPU memory allows, raise {setting}; otherwise add another server or \
             send fewer at once.",
            running.max(1.0)
        ),
    ))
}

fn still_rising(before: &Level, top: &Level) -> Finding {
    finding(
        format!("No limit reached with {} at once", top.concurrency),
        format!(
            "Throughput still rose from {:.0} to {:.0} tokens/s between {} and {} at once. Test \
             higher levels, such as `--concurrency {},{}`, to find where it stops.",
            before.tokens_per_sec,
            top.tokens_per_sec,
            before.concurrency,
            top.concurrency,
            top.concurrency * 2,
            top.concurrency * 4
        ),
    )
}

/// Nothing waits, nothing fails, and more requests bring no more throughput.
fn saturated(report: &LoadReport, top: &Level) -> Finding {
    let best = report.best_concurrency.unwrap_or(top.concurrency);
    let more = format!("More than {best} at once only makes each request slower.");
    let gpu = top.gpu.as_ref();
    let counters = gpu.and_then(|g| Some((g.dram_active_pct?, g.tensor_active_pct?)));
    if counters.is_some_and(|(dram, tensor)| is_memory_bound(dram, tensor)) {
        return finding(
            "Memory bandwidth limits the GPU".into(),
            format!(
                "{more} The GPU spends its time reading the model's weights from its memory, not \
                 calculating. Quantized weights are smaller and read faster; the next step is a \
                 GPU with more memory bandwidth."
            ),
        );
    }
    match gpu.and_then(|g| g.busy_pct) {
        Some(busy) if busy < GPU_WAITS_PCT => finding(
            "The GPU waits for the server software".into(),
            format!(
                "{more} Yet the GPU is busy only {busy:.0}% of the time, so the limit is on the \
                 CPU side: scheduling, turning text into tokens, or sending replies. Check \
                 whether the server's process uses a full CPU core, and update the server."
            ),
        ),
        Some(_) => finding(
            format!("The GPU is at its limit with {best} at once"),
            format!(
                "{more} To serve more, use quantized weights or a smaller model, or add a GPU."
            ),
        ),
        None => finding(
            format!("The server is at its limit with {best} at once"),
            format!(
                "{more} To see whether the GPU is the reason, run this test on the server's \
                 machine, where calibrate can read it."
            ),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{GpuUse, Latency, ServerUse, Workload, LOAD_VERSION};
    use super::*;

    fn latency(ms: f64) -> Option<Latency> {
        Latency::new(vec![ms / 1e3; 50])
    }

    /// A level at which `concurrency` requests share `tokens_per_sec` and each
    /// waits `ttft` ms before its 100 tokens.
    fn level(concurrency: u32, ttft: f64, tokens_per_sec: f64) -> Level {
        let total = f64::from(concurrency) * 100.0 / tokens_per_sec * 1e3;
        Level {
            concurrency,
            requests: 50,
            prompt_tokens: Some(500.0),
            ttft: latency(ttft),
            itl: latency((total - ttft) / 99.0),
            total: latency(total),
            requests_per_sec: tokens_per_sec / 100.0,
            tokens_per_sec,
            ..Default::default()
        }
    }

    fn report(levels: Vec<Level>) -> LoadReport {
        LoadReport {
            calibrate_load: LOAD_VERSION,
            calibrate_version: "x".into(),
            started_ms: 0,
            url: "http://localhost:8000/v1".into(),
            model: "m".into(),
            server: Server::Vllm,
            workload: Workload {
                api: "chat".into(),
                prompt_tokens: 500,
                output_tokens: 100,
            },
            duration_secs: 30.0,
            network_ms: None,
            gpu_name: None,
            cost_per_hour: Some(3.6),
            levels,
            best_concurrency: None,
            finding: Finding::default(),
            warnings: vec![],
        }
    }

    fn concluded(levels: Vec<Level>) -> LoadReport {
        let mut r = report(levels);
        r.conclude(None);
        r
    }

    fn title(levels: Vec<Level>) -> String {
        concluded(levels).finding.title
    }

    fn with_gpu(mut l: Level, busy: f64, counters: Option<(f64, f64)>) -> Level {
        l.gpu = Some(GpuUse {
            busy_pct: Some(busy),
            dram_active_pct: counters.map(|c| c.0),
            tensor_active_pct: counters.map(|c| c.1),
            ..Default::default()
        });
        l
    }

    fn with_server(mut l: Level, running: f64, waiting: f64, cache: f64) -> Level {
        l.server = Some(ServerUse {
            running: Some(running),
            waiting: Some(waiting),
            kv_cache_pct: Some(cache),
            preemptions: Some(0.0),
        });
        l
    }

    #[test]
    fn finds_the_best_level_and_its_cost() {
        let r = concluded(vec![
            level(1, 50.0, 100.0),
            level(8, 60.0, 970.0),
            level(32, 90.0, 1000.0),
        ]);
        assert_eq!(
            r.best_concurrency,
            Some(8),
            "97% of the best, for less wait"
        );
        assert_eq!(r.levels[2].usd_per_million_tokens, Some(1.0));
        assert_eq!(r.finding.title, "The server is at its limit with 8 at once");
    }

    #[test]
    fn a_server_that_still_scales_has_no_limit_yet() {
        let r = concluded(vec![level(1, 50.0, 100.0), level(8, 60.0, 700.0)]);
        assert_eq!(r.finding.title, "No limit reached with 8 at once");
        assert!(r.finding.action.contains("--concurrency 16,32"));
        assert!(title(vec![level(8, 50.0, 100.0)]).starts_with("One level"));
    }

    #[test]
    fn noise_does_not_make_a_crowded_level_the_best() {
        let mut four = level(4, 280.0, 118.0);
        (four.tokens_per_sec_low, four.tokens_per_sec_high) = (114.0, 122.0);
        let levels = vec![level(1, 210.0, 77.0), four, level(12, 4500.0, 125.0)];
        assert_eq!(concluded(levels).best_concurrency, Some(4));
    }

    #[test]
    fn a_distant_server_is_not_taken_for_a_slow_reader() {
        // 300 ms to reach the server, 20 ms to read a prompt.
        let mut far = level(1, 320.0, 60.0);
        far.itl = latency(10.0);
        let mut r = report(vec![far, level(32, 700.0, 2000.0)]);
        assert!(reading_prompts(0.0, &r.levels[0], &r.levels[1]).is_some());
        r.network_ms = Some(300.0);
        r.conclude(None);
        assert!(!r.finding.title.contains("Reading"), "{:?}", r.finding);
        assert!(r.warnings.iter().any(|w| w.contains("about 300 ms")));
        r.warnings.clear();
        r.network_ms = Some(3.0);
        r.conclude(None);
        assert!(!r.warnings.iter().any(|w| w.contains("network")));
    }

    #[test]
    fn a_queue_shows_in_the_replies_even_if_the_server_is_silent() {
        // 8 slots at 100 tokens/s each: of 32 requests, 24 wait.
        let mut levels = vec![level(1, 50.0, 100.0), level(8, 60.0, 800.0)];
        levels.push(level(32, 3000.0, 800.0));
        let r = concluded(levels.clone());
        assert_eq!(r.finding.title, "Requests wait in line with 32 at once");
        assert!(
            r.finding.action.contains("about 8 at a time"),
            "{:?}",
            r.finding
        );
        assert!(r.finding.action.contains("--max-num-seqs"));
        // What the server says wins over what its replies suggest.
        levels[2] = with_server(levels[2].clone(), 32.0, 0.0, 20.0);
        assert!(!title(levels.clone()).contains("wait in line"));
        levels[2] = with_server(levels[2].clone(), 16.0, 16.0, 20.0);
        let r = concluded(levels);
        assert!(r.finding.action.contains("about 16 at a time"));
    }

    #[test]
    fn a_full_cache_explains_a_queue_better_than_a_low_limit() {
        let full = with_server(level(32, 3000.0, 800.0), 8.0, 24.0, 99.0);
        let r = concluded(vec![level(1, 50.0, 100.0), full]);
        assert_eq!(r.finding.title, "The KV cache is full with 32 at once");
        assert!(r.finding.action.contains("--gpu-memory-utilization"));
        // Full but nobody waits: that is just good use of memory.
        let busy = with_server(level(32, 60.0, 800.0), 32.0, 0.0, 99.0);
        assert!(!title(vec![level(1, 50.0, 100.0), busy]).contains("cache"));
    }

    #[test]
    fn long_prompts_are_told_apart_from_a_queue() {
        // Reading takes 0.5 s and the server finishes 1.9 requests per second.
        let levels = vec![level(1, 500.0, 80.0), level(16, 5000.0, 190.0)];
        let r = concluded(levels);
        assert!(
            r.finding.title.starts_with("Reading prompts"),
            "{:?}",
            r.finding
        );
        assert!(r.finding.action.contains("500 ms to read"));
    }

    #[test]
    fn gpu_readings_say_why_throughput_stops() {
        let of = |busy, counters| {
            title(vec![
                level(1, 50.0, 100.0),
                level(8, 60.0, 990.0),
                with_gpu(level(16, 90.0, 1000.0), busy, counters),
            ])
        };
        assert_eq!(of(98.0, None), "The GPU is at its limit with 8 at once");
        assert_eq!(
            of(98.0, Some((75.0, 12.0))),
            "Memory bandwidth limits the GPU"
        );
        assert_eq!(
            of(98.0, Some((40.0, 60.0))),
            "The GPU is at its limit with 8 at once"
        );
        assert_eq!(of(35.0, None), "The GPU waits for the server software");
    }

    #[test]
    fn failures_come_first_then_the_hardware() {
        let fault = || Some(finding("GPU is thermal throttling".into(), String::new()));
        let mut r = report(vec![level(1, 50.0, 100.0), level(8, 60.0, 700.0)]);
        r.conclude(fault());
        assert_eq!(r.finding.title, "GPU is thermal throttling");
        r.levels[1].failed = 5;
        r.levels[1].error = Some("HTTP 429: slow down".into());
        r.conclude(fault());
        assert_eq!(r.finding.title, "Requests fail with 8 at once");
        assert_eq!(r.best_concurrency, Some(1), "never one with failures");
        assert!(r
            .finding
            .action
            .starts_with("5 of 50 failed: HTTP 429: slow down."));
        r.levels[1].failed = 50;
        r.conclude(None);
        assert_eq!(r.finding.title, "Every request fails with 8 at once");
    }

    #[test]
    fn says_when_figures_are_shaky() {
        let mut short = level(4, 50.0, 100.0);
        short.requests = 5;
        short.output_tokens = Some(30.0);
        short.itl = None;
        let r = concluded(vec![level(1, 50.0, 100.0), short]);
        let all = r.warnings.join("\n");
        for part in [
            "Fewer than 20",
            "ended before 100 tokens at 4",
            "one or two pieces",
        ] {
            assert!(all.contains(part), "{part}: {all}");
        }
        assert!(concluded(vec![level(1, 50.0, 100.0)]).warnings.is_empty());
    }
}
