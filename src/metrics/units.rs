//! Formatting helpers for optional hardware readings.

pub use calibrate_core::units::{fmt_count, fmt_usd};

/// "8.0 GiB", "512 MiB".
pub fn fmt_mib(mib: u64) -> String {
    if mib >= 1024 {
        format!("{:.1} GiB", mib as f64 / 1024.0)
    } else {
        format!("{mib} MiB")
    }
}

pub fn fmt_opt<T>(v: Option<T>, f: impl FnOnce(T) -> String) -> String {
    v.map(f).unwrap_or_else(|| "N/A".to_string())
}

pub fn fmt_pct(v: Option<f32>) -> String {
    fmt_opt(v, |p| format!("{p:.1}%"))
}

pub fn fmt_temp(v: Option<f32>) -> String {
    fmt_opt(v, |t| format!("{t:.0}°C"))
}

pub fn fmt_watts(v: Option<f32>) -> String {
    fmt_opt(v, |w| format!("{w:.0}W"))
}

/// "00:04:22"
pub fn fmt_hms(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(fmt_mib(8192), "8.0 GiB");
        assert_eq!(fmt_mib(300), "300 MiB");
        assert_eq!(fmt_temp(None), "N/A");
        assert_eq!(fmt_watts(Some(210.4)), "210W");
        assert_eq!(fmt_hms(262.0), "00:04:22");
    }
}
