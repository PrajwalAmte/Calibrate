//! How much of the session's wall-clock time went into training steps.
//!
//! Step times leave out evaluation, sample generation and checkpointing, so a
//! job can show healthy MFU while it spends most of its time on something
//! else. The hook's step end times show it: between two consecutive steps of
//! one process, whatever `step_s` does not cover was spent outside training.
//!
//! Counted over the whole session, not the analysis window, because an
//! evaluation every hour matters and would fall outside a five-minute window.

use std::collections::HashMap;

use serde::Serialize;

use crate::collectors::StepEvent;

/// Less than this is too short to judge.
const MIN_OBSERVED_SECS: f64 = 30.0;
const MIN_STEPS: u64 = 10;

/// Shares of the time between the first and last step seen, adding up to 100.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WallClock {
    /// Time between the first and last step seen, averaged over processes.
    pub observed_secs: f64,
    /// Inside training steps, including the wait for data.
    pub in_steps_pct: f64,
    /// Saving checkpoints between steps, when the hook times it.
    pub checkpoint_pct: f64,
    /// Everything else between steps: evaluation, generation, logging.
    pub other_pct: f64,
}

impl WallClock {
    pub fn outside_steps_pct(&self) -> f64 {
        self.checkpoint_pct + self.other_pct
    }
}

#[derive(Debug, Default)]
struct Process {
    last: Option<(u64, u64)>,
    span_s: f64,
    in_steps_s: f64,
    checkpoint_s: f64,
}

#[derive(Debug, Default)]
pub struct Timeline {
    processes: HashMap<u32, Process>,
    steps: u64,
}

impl Timeline {
    pub fn record(&mut self, e: &StepEvent) {
        let p = self.processes.entry(e.pid).or_default();
        let previous = p.last;
        if previous.is_some_and(|(step, _)| e.step <= step) {
            return; // replayed after a reconnect
        }
        p.last = Some((e.step, e.t_end_ms));
        // Lost events would look like time outside steps, so only count
        // directly consecutive ones.
        let Some((_, end)) = previous.filter(|(step, _)| step + 1 == e.step) else {
            return;
        };
        p.span_s += (e.t_end_ms as f64 - end as f64) / 1000.0;
        p.in_steps_s += e.step_s;
        p.checkpoint_s += e.checkpoint_s.unwrap_or(0.0).max(0.0);
        self.steps += 1;
    }

    pub fn summary(&self) -> Option<WallClock> {
        let sum = |f: fn(&Process) -> f64| self.processes.values().map(f).sum::<f64>();
        let in_steps = sum(|p| p.in_steps_s);
        // End times are rounded to milliseconds and come from another clock,
        // so the span can come out slightly shorter than the steps in it.
        let span = sum(|p| p.span_s).max(in_steps);
        let processes = self.processes.values().filter(|p| p.span_s > 0.0).count();
        let observed_secs = span / processes.max(1) as f64;
        if self.steps < MIN_STEPS || observed_secs < MIN_OBSERVED_SECS {
            return None;
        }
        let checkpoint = sum(|p| p.checkpoint_s).min(span - in_steps);
        let pct = |v: f64| v / span * 100.0;
        Some(WallClock {
            observed_secs,
            in_steps_pct: pct(in_steps),
            checkpoint_pct: pct(checkpoint),
            other_pct: pct(span - in_steps - checkpoint),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(pid: u32, step: u64, end_s: f64, step_s: f64, checkpoint_s: Option<f64>) -> StepEvent {
        StepEvent {
            pid,
            rank: None,
            step,
            t_end_ms: (end_s * 1000.0) as u64,
            step_s,
            data_s: None,
            checkpoint_s,
            compute_s: None,
            optimizer_s: None,
            tokens: None,
            samples: None,
            flops: None,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 0.1
    }

    #[test]
    fn time_between_steps_is_found() {
        // 0.4 s of training and 0.6 s of saving in every 2 s.
        let mut t = Timeline::default();
        for i in 1..=41 {
            t.record(&step(1, i, i as f64 * 2.0, 0.4, Some(0.6)));
        }
        let w = t.summary().unwrap();
        assert!(close(w.observed_secs, 80.0), "{w:?}");
        assert!(close(w.in_steps_pct, 20.0) && close(w.checkpoint_pct, 30.0));
        assert!(close(w.other_pct, 50.0) && close(w.outside_steps_pct(), 80.0));
    }

    #[test]
    fn back_to_back_steps_fill_the_time_on_every_rank() {
        let mut t = Timeline::default();
        for i in 1..=400 {
            // 133.3 ms steps: end times are truncated to whole milliseconds.
            t.record(&step(1, i, i as f64 * 0.1333, 0.1333, None));
            t.record(&step(2, i, i as f64 * 0.1333, 0.1333, None));
        }
        let w = t.summary().unwrap();
        assert!(close(w.in_steps_pct, 100.0), "{w:?}");
        assert!(close(w.observed_secs, 53.2), "per process: {w:?}");
    }

    #[test]
    fn lost_and_repeated_events_are_not_time_outside_steps() {
        let mut t = Timeline::default();
        for i in (1..=20).chain(1..=20).chain(60..=80) {
            t.record(&step(1, i, i as f64 * 2.0, 2.0, None));
        }
        assert!(close(t.summary().unwrap().in_steps_pct, 100.0));
    }

    #[test]
    fn a_short_run_is_not_judged() {
        let mut t = Timeline::default();
        for i in 1..=20 {
            t.record(&step(1, i, i as f64, 0.1, None));
        }
        assert!(t.summary().is_none());
    }
}
