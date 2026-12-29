//! What a model server says about itself on its Prometheus `/metrics` page.

use calibrate_core::load::{Server, ServerUse};

/// Names of the same four figures in each server. The cache is a share from 0 to 1.
struct Names {
    server: Server,
    running: &'static str,
    waiting: &'static str,
    cache: &'static [&'static str],
    preemptions: Option<&'static str>,
}

const NAMES: [Names; 3] = [
    Names {
        server: Server::Vllm,
        running: "vllm:num_requests_running",
        waiting: "vllm:num_requests_waiting",
        // The second is an older name.
        cache: &["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
        preemptions: Some("vllm:num_preemptions_total"),
    },
    Names {
        server: Server::Sglang,
        running: "sglang:num_running_reqs",
        waiting: "sglang:num_queue_reqs",
        cache: &["sglang:token_usage"],
        preemptions: None,
    },
    Names {
        server: Server::LlamaCpp,
        running: "llamacpp:requests_processing",
        waiting: "llamacpp:requests_deferred",
        cache: &[],
        preemptions: None,
    },
];

/// One look at the page.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub server: Server,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub cache_pct: Option<f64>,
    pub preemptions: Option<f64>,
}

/// The values of a metric, one per engine.
fn values<'a>(page: &'a str, name: &'a str) -> impl Iterator<Item = f64> + 'a {
    page.lines().filter_map(move |line| {
        let rest = line.strip_prefix(name)?;
        let (labels, value) = match rest.strip_prefix('{') {
            Some(rest) => rest.rsplit_once('}')?,
            None => ("", rest),
        };
        // SGLang repeats its totals for each priority.
        if labels.contains("priority=\"") && !labels.contains("priority=\"\"") {
            return None;
        }
        if !value.starts_with(char::is_whitespace) {
            return None; // a longer name
        }
        value.split_whitespace().next()?.parse().ok()
    })
}

/// `None` if this is not the page of a server we know.
pub fn read(page: &str) -> Option<Reading> {
    let names = NAMES
        .iter()
        .find(|n| values(page, n.running).next().is_some())?;
    let sum = |name| values(page, name).reduce(|a, b| a + b);
    Some(Reading {
        server: names.server,
        running: sum(names.running),
        waiting: sum(names.waiting),
        cache_pct: names
            .cache
            .iter()
            .find_map(|name| values(page, name).reduce(f64::max))
            .map(|share| share * 100.0),
        preemptions: names.preemptions.and_then(sum),
    })
}

/// The readings of one level together. `None` without any.
pub fn summarise(readings: &[Reading]) -> Option<ServerUse> {
    let (first, last) = (readings.first()?, readings.last()?);
    let all = |f: fn(&Reading) -> Option<f64>| readings.iter().filter_map(f);
    let mean = |f| {
        let n = all(f).count();
        (n > 0).then(|| all(f).sum::<f64>() / n as f64)
    };
    Some(ServerUse {
        running: mean(|r| r.running),
        waiting: mean(|r| r.waiting),
        kv_cache_pct: all(|r| r.cache_pct).reduce(f64::max),
        // A counter since the server started.
        preemptions: first
            .preemptions
            .zip(last.preemptions)
            .map(|(a, b)| (b - a).max(0.0)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VLLM: &str = "\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine=\"0\",model_name=\"a}b\"} 12.0
vllm:num_requests_running{engine=\"1\",model_name=\"a}b\"} 8.0
vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 3.0
vllm:num_requests_waiting_by_reason{engine=\"0\",reason=\"capacity\"} 3.0
vllm:kv_cache_usage_perc{engine=\"0\"} 0.42
vllm:kv_cache_usage_perc{engine=\"1\"} 0.97
vllm:num_preemptions_total{engine=\"0\"} 5.0
vllm:num_preemptions_created{engine=\"0\"} 1.7e+09
";

    #[test]
    fn reads_every_engine_of_vllm() {
        let r = read(VLLM).unwrap();
        assert_eq!(r.server, Server::Vllm);
        assert_eq!((r.running, r.waiting), (Some(20.0), Some(3.0)));
        assert_eq!((r.cache_pct, r.preemptions), (Some(97.0), Some(5.0)));

        let mut later = r.clone();
        later.preemptions = Some(9.0);
        later.waiting = Some(5.0);
        let level = summarise(&[r, later]).unwrap();
        assert_eq!((level.waiting, level.preemptions), (Some(4.0), Some(4.0)));
        assert!(summarise(&[]).is_none());
    }

    #[test]
    fn reads_other_servers_and_ignores_other_pages() {
        let llama = "llamacpp:requests_processing 4\nllamacpp:requests_deferred 2\n";
        let r = read(llama).unwrap();
        assert_eq!((r.running, r.waiting), (Some(4.0), Some(2.0)));
        assert_eq!((r.cache_pct, r.preemptions), (None, None));

        let sglang = "sglang:num_running_reqs{priority=\"\"} 6.0\n\
                      sglang:num_running_reqs{priority=\"1\"} 6.0\n\
                      sglang:num_queue_reqs{priority=\"\"} 1.0\nsglang:token_usage{} 0.5\n";
        let r = read(sglang).unwrap();
        assert_eq!((r.running, r.cache_pct), (Some(6.0), Some(50.0)));

        assert!(read("node_cpu_seconds_total 1\n<html>").is_none());
    }
}
