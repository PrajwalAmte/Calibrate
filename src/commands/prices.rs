//! `calibrate prices`.

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::cli::PricesArgs;
use crate::plan::providers::{self, Prices};
use crate::plan::{GpuListing, SkippedProvider};

/// A price list with its age, readable by `plan --prices-file`.
#[derive(Serialize)]
struct Snapshot {
    /// RFC 3339, UTC.
    generated_at: String,
    source: String,
    skipped_providers: Vec<SkippedProvider>,
    listings: Vec<GpuListing>,
}

pub async fn run(args: PricesArgs) -> Result<()> {
    let filter = args
        .providers
        .or_else(|| crate::config::get().file.plan.providers.clone());
    let prices = providers::fetch_all(filter.as_deref(), true).await?;
    for s in &prices.skipped {
        eprintln!("{}: {}", s.name, s.reason);
    }
    let json = snapshot(prices, jiff::Timestamp::now().to_string())?;
    match args.output {
        Some(p) => {
            std::fs::write(&p, json).with_context(|| format!("writing {}", p.display()))?;
            println!("{}", p.display());
        }
        None => println!("{json}"),
    }
    Ok(())
}

fn snapshot(prices: Prices, generated_at: String) -> Result<String> {
    if prices.listings.is_empty() {
        bail!("no provider returned prices. Check network and proxy settings");
    }
    let mut listings = prices.listings;
    // Vast.ai offers arrive in no particular order; keep files comparable.
    listings.sort_by(|a, b| {
        (&a.provider, &a.gpu_model, a.gpu_count).cmp(&(&b.provider, &b.gpu_model, b.gpu_count))
    });
    Ok(serde_json::to_string_pretty(&Snapshot {
        generated_at,
        source: prices.source,
        skipped_providers: prices.skipped,
        listings,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{parse_listings, AvailabilityStatus, ListingFlag};

    fn prices(gpus: &[&str]) -> Prices {
        Prices {
            listings: gpus
                .iter()
                .map(|g| GpuListing {
                    provider: "Vast.ai".into(),
                    gpu_model: (*g).into(),
                    gpu_count: 2,
                    vram_per_gpu_gib: 24.0,
                    hourly_usd: 0.5,
                    availability: AvailabilityStatus::Available,
                    flags: vec![ListingFlag::PriceVolatile],
                })
                .collect(),
            skipped: vec![],
            source: "live".into(),
        }
    }

    #[test]
    fn a_saved_list_is_a_valid_prices_file() {
        let json = snapshot(prices(&["RTX 4090", "L4"]), "2026-01-01T00:00:00Z".into()).unwrap();
        // Sorted by GPU, otherwise unchanged.
        let expected = prices(&["L4", "RTX 4090"]).listings;
        assert_eq!(parse_listings(&json).unwrap(), expected);
    }

    #[test]
    fn an_empty_list_is_an_error() {
        assert!(snapshot(prices(&[]), String::new()).is_err());
    }
}
