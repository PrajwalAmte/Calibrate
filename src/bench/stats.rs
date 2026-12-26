use serde::{Deserialize, Serialize};

/// Summary statistics for a single (runtime, batch_size) benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchStats {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    /// Batches per second under sustained load, measured in a window of its
    /// own: not simply 1 / mean latency.
    pub throughput_rps: f64,
    pub stddev_ms: f64,
    /// Coefficient of variation (stddev / mean).
    pub cv: f64,
    pub sample_count: u64,
}

impl BenchStats {
    /// All zeros without samples.
    pub fn new(mut latencies_us: Vec<u64>, throughput_rps: f64) -> Self {
        latencies_us.sort_unstable();
        let count = latencies_us.len();
        let ms = |us: u64| us as f64 / 1e3;
        let percentile = |p: f64| {
            let rank = (p * count as f64).ceil() as usize;
            latencies_us.get(rank.max(1) - 1).map_or(0.0, |&us| ms(us))
        };
        let mean_ms = latencies_us.iter().map(|&us| ms(us)).sum::<f64>() / count.max(1) as f64;
        let squares = latencies_us
            .iter()
            .fold(0.0, |sum, &us| sum + (ms(us) - mean_ms).powi(2));
        let stddev_ms = (squares / (count.max(2) - 1) as f64).sqrt();
        Self {
            p50_ms: percentile(0.50),
            p95_ms: percentile(0.95),
            p99_ms: percentile(0.99),
            min_ms: percentile(0.0),
            max_ms: percentile(1.0),
            throughput_rps,
            stddev_ms,
            cv: if mean_ms > 0.0 {
                stddev_ms / mean_ms
            } else {
                0.0
            },
            sample_count: count as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_measured_samples() {
        // 98 × 10 ms and 2 × 100 ms, slowest first.
        let mut samples = vec![100_000; 2];
        samples.extend([10_000; 98]);
        let stats = BenchStats::new(samples, 7.0);
        assert_eq!((stats.p50_ms, stats.p95_ms), (10.0, 10.0));
        assert_eq!((stats.p99_ms, stats.max_ms), (100.0, 100.0));
        assert_eq!(stats.min_ms, 10.0);
        assert_eq!(stats.sample_count, 100);
        assert_eq!(stats.throughput_rps, 7.0);
        assert!((stats.stddev_ms - 12.663).abs() < 0.001);
        assert!((stats.cv - 12.663 / 11.8).abs() < 0.001);
    }

    #[test]
    fn equal_samples_do_not_vary() {
        assert_eq!(BenchStats::new(vec![20_000; 50], 0.0).cv, 0.0);
        assert_eq!(BenchStats::new(vec![20_000], 0.0).stddev_ms, 0.0);
    }

    #[test]
    fn no_samples_are_all_zeros() {
        let stats = BenchStats::new(vec![], 0.0);
        assert_eq!((stats.sample_count, stats.p99_ms, stats.cv), (0, 0.0, 0.0));
    }
}
