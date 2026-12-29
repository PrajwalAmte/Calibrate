//! What the server's GPUs did during a load test.

use std::collections::BTreeMap;

use super::{mean, GpuUse};
use crate::analysis::bottleneck::Bottleneck;
use crate::gpu_specs::SpecDb;
use crate::report::Finding;
use crate::samples::{GpuSample, Tick};
use crate::session::analyzer::{Analyzer, SessionConfig};

/// A GPU that is busy for less than this does not serve the model.
const IN_USE_PCT: f64 = 5.0;

/// The GPUs that worked during these ticks, by index.
pub fn in_use(ticks: &[Tick]) -> Vec<u32> {
    let mut busy: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for gpu in ticks.iter().flat_map(|t| &t.gpus) {
        busy.entry(gpu.index)
            .or_default()
            .extend(gpu.busy_pct().map(f64::from));
    }
    busy.into_iter()
        .filter(|(_, pct)| mean(pct.iter().copied()).is_some_and(|p| p >= IN_USE_PCT))
        .map(|(index, _)| index)
        .collect()
}

/// `None` if there is no sample of a GPU.
pub fn summarise(ticks: &[Tick]) -> Option<GpuUse> {
    let of = |f: &dyn Fn(&GpuSample) -> Option<f64>| {
        mean(ticks.iter().flat_map(|t| &t.gpus).filter_map(f))
    };
    let gib = |mib: Option<u64>| mib.map(|m| m as f64 / 1024.0);
    ticks.iter().any(|t| !t.gpus.is_empty()).then(|| GpuUse {
        busy_pct: of(&|g| g.busy_pct().map(f64::from)),
        tensor_active_pct: of(&|g| g.prof?.tensor_active_pct.map(f64::from)),
        dram_active_pct: of(&|g| g.prof?.dram_active_pct.map(f64::from)),
        vram_used_gib: of(&|g| gib(g.vram_used_mib)),
        vram_total_gib: of(&|g| gib(g.vram_total_mib)),
        power_w: of(&|g| g.power_w.map(f64::from)),
    })
}

/// Heat, a power limit or a hardware fault that slowed the GPUs for at least
/// half of these ticks, found and explained as in a training session.
pub fn hardware_fault(ticks: &[Tick], cfg: SessionConfig, specs: SpecDb) -> Option<Finding> {
    let mut analyzer = Analyzer::new(cfg, specs);
    let faults: Vec<Finding> = ticks
        .iter()
        .map(|tick| analyzer.ingest(tick.clone()).recommendation)
        .filter(|r| {
            matches!(
                r.kind,
                Bottleneck::ThermalThrottle
                    | Bottleneck::PowerCapped
                    | Bottleneck::HardwareSlowdown
            )
        })
        .map(|r| Finding {
            title: r.title,
            action: r.action,
        })
        .collect();
    if faults.len() * 2 < ticks.len() {
        return None;
    }
    faults.into_iter().next_back()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samples::testing::{gpu, tick};
    use crate::samples::{GpuScope, Throttle};

    fn ticks(change: impl Fn(&mut GpuSample)) -> Vec<Tick> {
        (0..10)
            .map(|i| {
                let mut serving = gpu(1, 90.0);
                change(&mut serving);
                tick(i * 1000, vec![gpu(0, 0.0), serving], None)
            })
            .collect()
    }

    fn fault(ticks: &[Tick]) -> Option<Finding> {
        let cfg = SessionConfig {
            mode: "device".into(),
            pid: None,
            backend: "nvml".into(),
            metrics_source: "nvml".into(),
            scope: GpuScope::Device,
            hostname: String::new(),
            cost_per_hour: None,
            target_mfu: None,
            warnings: vec![],
        };
        hardware_fault(ticks, cfg, SpecDb::builtin())
    }

    #[test]
    fn idle_gpus_are_told_apart() {
        let all = ticks(|_| ());
        assert_eq!(in_use(&all), [1]);
        assert_eq!(summarise(&all).unwrap().busy_pct, Some(45.0), "both");
        assert!(summarise(&[]).is_none());
        assert!(summarise(&[tick(0, vec![], None)]).is_none());
    }

    #[test]
    fn only_lasting_hardware_faults_count() {
        let hot = Throttle {
            hw_thermal: true,
            ..Default::default()
        };
        let healthy = ticks(|_| ());
        let hot = ticks(|g| g.throttle = Some(hot));
        assert!(fault(&healthy).is_none());
        assert!(fault(&hot).unwrap().title.contains("thermal"));
        let brief = [&healthy[..7], &hot[7..]].concat();
        assert!(fault(&brief).is_none());
    }
}
