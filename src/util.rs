//! Small shared helpers.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

/// Run a command to completion, killing it if it exceeds `timeout`.
///
/// stdout/stderr are drained on background threads so a chatty child cannot
/// deadlock on a full pipe while we wait.
pub fn output_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output> {
    let program = format!("{:?}", cmd.get_program());
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to launch {program}"))?;
    let mut out = child.stdout.take().expect("piped");
    let mut err = child.stderr.take().expect("piped");
    let out_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        b
    });
    let err_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        b
    });
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            bail!(
                "{program} timed out after {:.0}s and was killed",
                timeout.as_secs_f64()
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Ok(Output {
        status,
        stdout: out_t.join().unwrap_or_default(),
        stderr: err_t.join().unwrap_or_default(),
    })
}

/// "At most once per `every`". The caller passes the time in, so the rule can
/// be tested with made-up instants instead of sleeping.
#[derive(Debug, Clone, Copy)]
pub struct Throttle {
    every: Duration,
    last: Option<Instant>,
}

impl Throttle {
    /// Ready immediately.
    pub fn new(every: Duration) -> Self {
        Self { every, last: None }
    }

    /// First ready `every` after `now`, as if it had just fired.
    pub fn started_at(every: Duration, now: Instant) -> Self {
        Self {
            every,
            last: Some(now),
        }
    }

    pub fn ready(&self, now: Instant) -> bool {
        self.last
            .is_none_or(|t| now.saturating_duration_since(t) >= self.every)
    }

    pub fn fire(&mut self, now: Instant) {
        self.last = Some(now);
    }

    /// Fire if ready; returns whether it fired.
    pub fn try_fire(&mut self, now: Instant) -> bool {
        let ready = self.ready(now);
        if ready {
            self.fire(now);
        }
        ready
    }
}

/// This machine's name.
pub fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: gethostname writes at most buf.len() bytes.
    let r = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if r == 0 {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    } else {
        "unknown".into()
    }
}

/// Where `program` is on `PATH`.
pub fn which(program: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(program))
        .find(|path| path.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_output() {
        let o = output_with_timeout(
            Command::new("sh").args(["-c", "echo hi; echo err >&2"]),
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(o.status.success());
        assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "hi");
        assert_eq!(String::from_utf8_lossy(&o.stderr).trim(), "err");
    }

    #[test]
    fn kills_on_timeout() {
        let t = Instant::now();
        let e = output_with_timeout(Command::new("sleep").arg("30"), Duration::from_millis(300))
            .unwrap_err();
        assert!(e.to_string().contains("timed out"));
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn large_output_does_not_deadlock() {
        let o = output_with_timeout(
            Command::new("sh").args(["-c", "head -c 2000000 /dev/zero"]),
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(o.stdout.len(), 2_000_000);
    }

    #[test]
    fn which_finds_sh() {
        assert!(which("sh").is_some());
        assert!(which("definitely-not-a-real-binary-xyz").is_none());
    }

    #[test]
    fn fires_at_most_once_per_period_without_sleeping() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut t = Throttle::new(s(60));
        assert!(t.try_fire(t0), "a new throttle is ready at once");
        assert!(!t.try_fire(t0 + s(59)));
        assert!(t.try_fire(t0 + s(60)), "exactly one period later");
        assert!(!t.ready(t0 + s(119)));
        assert!(t.ready(t0 + s(120)));
    }

    #[test]
    fn started_throttle_waits_one_period_and_tolerates_clock_skew() {
        let t0 = Instant::now() + Duration::from_secs(10);
        let mut t = Throttle::started_at(Duration::from_secs(5), t0);
        assert!(!t.ready(t0));
        // An instant before the last firing must not panic or fire.
        assert!(!t.try_fire(t0 - Duration::from_secs(1)));
        assert!(t.try_fire(t0 + Duration::from_secs(5)));
    }

    #[test]
    fn fire_resets_the_period() {
        let t0 = Instant::now();
        let mut t = Throttle::new(Duration::from_secs(5));
        t.fire(t0 + Duration::from_secs(3));
        assert!(!t.ready(t0 + Duration::from_secs(7)));
        assert!(t.ready(t0 + Duration::from_secs(8)));
    }
}
