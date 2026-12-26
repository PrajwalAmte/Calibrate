use crate::metrics::units::fmt_count;
use crate::plan::{ListingFlag, PlanReport, RankedListing};

/// How each listing flag is shown: in the Flags column and in the legend.
const FLAGS: &[(ListingFlag, &str, &str)] = &[
    (
        ListingFlag::CommunityCloud,
        "c",
        "Community cloud — third-party hosts, fewer reliability guarantees.",
    ),
    (
        ListingFlag::Spot,
        "*",
        "Spot / preemptible — may be interrupted.",
    ),
    (
        ListingFlag::PriceVolatile,
        "~",
        "Marketplace price — may change before launch.",
    ),
    (
        ListingFlag::LowReliability,
        "low-rel",
        "Host reliability score below 95%.",
    ),
    (
        ListingFlag::CurrentlyUnavailable,
        "!",
        "No capacity right now.",
    ),
    (
        ListingFlag::UnknownGpu,
        "?",
        "GPU not in the spec database — no estimate.",
    ),
];

/// The plan as text for the terminal.
pub fn terminal(report: &PlanReport) -> String {
    let mut o = String::new();
    let mut ln = |s: String| {
        o.push_str(&s);
        o.push('\n');
    };
    let w = &report.workload;
    let m = &w.model;
    let v = &w.vram;

    ln(String::new());
    let moe = if (m.active_param_count_b - m.param_count_b).abs() > 0.01 {
        format!(", {} active", fmt_count(m.active_param_count_b * 1e9))
    } else {
        String::new()
    };
    ln(format!(
        "  Model:     {}  ({} parameters{moe}; source: {})",
        m.model_id,
        fmt_count(m.param_count_b * 1e9),
        serde_json::to_value(m.param_source)
            .ok()
            .and_then(|x| x.as_str().map(str::to_string))
            .unwrap_or_default()
    ));
    ln(format!(
        "  Setup:     {:?} • {:?} • micro-batch {} • {} tokens/example",
        w.setup.method, w.setup.optimizer_lib, w.setup.micro_batch, w.setup.seq_len
    ));
    ln(format!(
        "  Required:  {:.1} GiB VRAM on a single GPU{}",
        w.required_vram_gib,
        if w.fitting_tiers.is_empty() {
            " — larger than any single GPU; use DeepSpeed ZeRO-3 across several".to_string()
        } else {
            format!("  (fits {})", w.fitting_tiers.join(", "))
        }
    ));
    if let (Some(t), Some(f)) = (w.total_tokens, w.total_hardware_flops) {
        ln(format!(
            "  Work:      {} tokens × {} epoch(s) → {:.2e} FLOPs (incl. recomputation)",
            fmt_count(t / w.epochs.max(1) as f64),
            w.epochs,
            f
        ));
    } else {
        ln("  Work:      pass --dataset-rows for duration and cost estimates".into());
    }
    ln(String::new());

    ln(format!("  {:<28}  {:>8}", "Component (per GPU)", "GiB"));
    ln(format!("  {}  {}", "-".repeat(28), "-".repeat(8)));
    for (name, val) in [
        ("Weights", v.weights_gib),
        ("Gradients", v.gradients_gib),
        ("Optimizer states", v.optimizer_gib),
        ("Activations (checkpointed)", v.activations_gib),
        ("Logits + loss buffer", v.logits_gib),
        ("Runtime + allocator", v.overhead_gib),
    ] {
        ln(format!("  {name:<28}  {val:>8.2}"));
    }
    ln(format!("  {}  {}", "-".repeat(28), "-".repeat(8)));
    ln(format!("  {:<28}  {:>8.2}", "Total", v.total_gib));
    for n in &v.notes {
        ln(format!("    · {n}"));
    }

    if report.listings.is_empty() {
        ln(String::new());
        ln(format!(
            "  No listing has enough VRAM per GPU ({} too small).",
            report.excluded_too_small
        ));
    } else {
        let rec = report.recommendation.as_ref().map(|r| &r.listing);
        ln(String::new());
        ln(format!(
            "  {:<9}  {:<28}  {:>6}  {:>7}  {:>11}  {:>16}  Flags",
            "Provider", "GPU", "VRAM", "$/hr", "Duration", "Est. Cost"
        ));
        ln(format!(
            "  {:-<9}  {:-<28}  {:-<6}  {:-<7}  {:-<11}  {:-<16}  -----",
            "", "", "", "", "", ""
        ));
        for l in &report.listings {
            let best = rec.is_some_and(|r| r.listing == l.listing);
            let marker = if best { ">" } else { " " };
            let gpu = l.display_gpu();
            let gpu = if gpu.chars().count() > 28 {
                format!("{}…", gpu.chars().take(27).collect::<String>())
            } else {
                gpu
            };
            ln(format!(
                "{marker} {:<9}  {:<28}  {:>5.0}G  {:>7.2}  {:>11}  {:>16}  {}{}",
                l.listing.provider,
                gpu,
                l.listing.vram_per_gpu_gib,
                l.listing.hourly_usd,
                l.duration_range
                    .as_ref()
                    .map_or("n/a".into(), |d| d.display()),
                l.cost_range.as_ref().map_or("n/a".into(), |c| c.display()),
                flags(l),
                if l.over_budget { " $!" } else { "" }
            ));
        }
        ln(String::new());
        for (flag, symbol, meaning) in FLAGS {
            if report.listings.iter().any(|l| l.listing.has(*flag)) {
                ln(format!("  {symbol:<2} {meaning}"));
            }
        }
        if report.listings.iter().any(|l| l.over_budget) {
            ln("  $! Over --budget (never recommended).".into());
        }
        if report.excluded_too_small > 0 {
            ln(format!(
                "  {} listing(s) hidden: not enough VRAM per GPU.",
                report.excluded_too_small
            ));
        }
    }

    ln(String::new());
    match &report.recommendation {
        Some(r) => {
            ln(format!(
                "  Recommendation: {} {} at ${:.2}/hr",
                r.listing.listing.provider,
                r.listing.display_gpu(),
                r.listing.listing.hourly_usd
            ));
            ln(format!("    {}", r.rationale));
            if let Some(alt) = &r.safe_alternative {
                ln(format!(
                    "  Stable-price alternative: {} {} at ${:.2}/hr{}",
                    alt.listing.provider,
                    alt.display_gpu(),
                    alt.listing.hourly_usd,
                    alt.cost_range
                        .as_ref()
                        .map(|c| format!(" (est. {})", c.display()))
                        .unwrap_or_default()
                ));
            }
        }
        None => ln("  No recommendation: no launchable listing fits the VRAM and budget.".into()),
    }

    ln(String::new());
    ln("  Assumptions:".into());
    for a in &w.assumptions {
        ln(format!("    · {a}"));
    }
    ln(format!(
        "    · prices: {} (fetched {})",
        report.price_source,
        report
            .generated_at
            .parse::<jiff::Timestamp>()
            .map(|t| t.strftime("%Y-%m-%d %H:%M UTC").to_string())
            .unwrap_or_else(|_| report.generated_at.clone())
    ));
    if !report.skipped_providers.is_empty() {
        ln(String::new());
        ln("  Notes:".into());
        for s in &report.skipped_providers {
            ln(format!("    {}: {}", s.name, s.reason));
        }
    }
    ln(String::new());
    o
}

fn flags(l: &RankedListing) -> String {
    let symbols: Vec<&str> = FLAGS
        .iter()
        .filter(|(flag, ..)| l.listing.has(*flag))
        .map(|(_, symbol, _)| *symbol)
        .collect();
    symbols.join(" ")
}
