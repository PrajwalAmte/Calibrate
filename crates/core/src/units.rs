//! Human-readable durations, prices and counts.

/// Human duration for estimates: "45s", "12m", "3.4h", "2.1d".
pub fn fmt_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "n/a".into();
    }
    if secs < 90.0 {
        format!("{secs:.0}s")
    } else if secs < 90.0 * 60.0 {
        format!("{:.0}m", secs / 60.0)
    } else if secs < 48.0 * 3600.0 {
        format!("{:.1}h", secs / 3600.0)
    } else {
        format!("{:.1}d", secs / 86400.0)
    }
}

/// "$0.42", "$1,234", "<$0.01".
pub fn fmt_usd(v: f64) -> String {
    if !v.is_finite() {
        return "n/a".into();
    }
    if v > 0.0 && v < 0.01 {
        return "<$0.01".into();
    }
    if v >= 1000.0 {
        let whole = v.round() as u64;
        let s = whole.to_string();
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(c);
        }
        return format!("${out}");
    }
    format!("${v:.2}")
}

/// "950", "12.3K", "1.24M", "8.03B".
pub fn fmt_count(v: f64) -> String {
    let (d, suffix) = match v.abs() {
        a if a >= 1e9 => (1e9, "B"),
        a if a >= 1e6 => (1e6, "M"),
        a if a >= 1e3 => (1e3, "K"),
        _ => return format!("{v:.0}"),
    };
    let x = v / d;
    if x.abs() >= 100.0 {
        format!("{x:.0}{suffix}")
    } else if x.abs() >= 10.0 {
        format!("{x:.1}{suffix}")
    } else {
        format!("{x:.2}{suffix}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(fmt_duration(30.0), "30s");
        assert_eq!(fmt_duration(1800.0), "30m");
        assert_eq!(fmt_duration(3.0 * 3600.0), "3.0h");
        assert_eq!(fmt_duration(3.0 * 86400.0), "3.0d");
        assert_eq!(fmt_usd(0.004), "<$0.01");
        assert_eq!(fmt_usd(0.0), "$0.00");
        assert_eq!(fmt_usd(12.345), "$12.35");
        assert_eq!(fmt_usd(1234567.0), "$1,234,567");
        assert_eq!(fmt_count(950.0), "950");
        assert_eq!(fmt_count(1_237_248.0), "1.24M");
        assert_eq!(fmt_count(22_565_763.0), "22.6M");
        assert_eq!(fmt_count(8.03e9), "8.03B");
        assert_eq!(fmt_count(150_000.0), "150K");
    }
}
