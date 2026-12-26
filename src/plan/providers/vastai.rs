use std::collections::HashMap;

use anyhow::Result;
use serde_json::Value;

use crate::plan::{AvailabilityStatus, GpuListing, ListingFlag};

const ENDPOINT: &str = "https://console.vast.ai/api/v0/bundles/";

/// Offers below this reliability score are excluded.
const MIN_RELIABILITY: f64 = 0.90;

/// A reply holds at most 64 offers, cheapest first, so one request only ever
/// shows small cards. Ask again for each class of card, by memory in MB.
const MIN_GPU_RAM_MB: [u32; 4] = [0, 23_000, 39_000, 79_000];

pub async fn fetch_listings() -> Result<Vec<GpuListing>> {
    let requests = MIN_GPU_RAM_MB.map(|mb| tokio::spawn(fetch_offers(mb)));
    let mut replies = Vec::new();
    for request in requests {
        replies.push(request.await?);
    }
    parse(&merge(replies)?)
}

async fn fetch_offers(min_gpu_ram_mb: u32) -> Result<Value> {
    let query = serde_json::json!({
        "rentable": { "eq": true },
        "verified": { "eq": true },
        "gpu_ram": { "gte": min_gpu_ram_mb },
        "order": [["dph_total", "asc"]],
        "type": "on-demand"
    });
    let reply = crate::net::client(None)?
        .get(ENDPOINT)
        .query(&[("q", query.to_string())])
        .send()
        .await?
        .error_for_status()?;
    Ok(reply.json().await?)
}

/// All offers in one reply. Fails only when no request succeeded.
fn merge(replies: Vec<Result<Value>>) -> Result<Value> {
    let mut offers = Vec::new();
    let mut problem = None;
    let mut any = false;
    for reply in replies {
        match reply {
            Ok(mut v) => {
                any = true;
                if let Some(o) = v["offers"].as_array_mut() {
                    offers.append(o);
                }
            }
            Err(e) => {
                tracing::debug!("Vast.ai request failed: {e:#}");
                problem.get_or_insert(e);
            }
        }
    }
    match problem {
        Some(e) if !any => Err(e),
        _ => Ok(serde_json::json!({ "offers": offers })),
    }
}

/// Cheapest offer from a reliable, verified host per (GPU model, GPU count).
pub fn parse(v: &Value) -> Result<Vec<GpuListing>> {
    let offers = v["offers"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("unexpected Vast.ai response shape (no `offers`)"))?;
    let mut best: HashMap<(String, u32), GpuListing> = HashMap::new();
    for o in offers {
        let Some(name) = o["gpu_name"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(dph) = o["dph_total"].as_f64().filter(|p| *p > 0.0) else {
            continue;
        };
        if !o["rentable"].as_bool().unwrap_or(false) {
            continue;
        }
        // Vast.ai withdraws verification from machines that fail its tests.
        if o["verification"].as_str().is_some_and(|x| x != "verified") {
            continue;
        }
        let rel = o["reliability2"]
            .as_f64()
            .or_else(|| o["reliability"].as_f64())
            .unwrap_or(0.0);
        if rel < MIN_RELIABILITY {
            continue;
        }
        // gpu_ram is per GPU, in MB.
        let Some(per_gpu_mb) = o["gpu_ram"].as_f64().filter(|r| *r > 0.0) else {
            continue;
        };
        let count = o["num_gpus"].as_u64().unwrap_or(1).max(1) as u32;
        let mut flags = vec![ListingFlag::PriceVolatile];
        if rel < 0.95 {
            flags.push(ListingFlag::LowReliability);
        }
        let listing = GpuListing {
            provider: "Vast.ai".into(),
            gpu_model: name.to_string(),
            gpu_count: count,
            vram_per_gpu_gib: per_gpu_mb / 1024.0,
            hourly_usd: dph,
            availability: AvailabilityStatus::Available,
            flags,
        };
        best.entry((name.to_string(), count))
            .and_modify(|e| {
                if dph < e.hourly_usd {
                    *e = listing.clone();
                }
            })
            .or_insert(listing);
    }
    Ok(best.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_cheapest_per_model_and_count() {
        let v = serde_json::json!({"offers":[
            {"gpu_name":"RTX 4090","dph_total":0.40,"rentable":true,"reliability2":0.99,"gpu_ram":24564,"num_gpus":1},
            {"gpu_name":"RTX 4090","dph_total":0.35,"rentable":true,"reliability2":0.93,"gpu_ram":24564,"num_gpus":1},
            {"gpu_name":"RTX 4090","dph_total":2.80,"rentable":true,"reliability2":0.99,"gpu_ram":24564,"num_gpus":8},
            {"gpu_name":"RTX 4090","dph_total":0.10,"rentable":true,"reliability2":0.50,"gpu_ram":24564,"num_gpus":1},
            {"gpu_name":"RTX 4090","dph_total":0.05,"rentable":false,"reliability2":0.99,"gpu_ram":24564,"num_gpus":1}
        ]});
        let mut l = parse(&v).unwrap();
        l.sort_by_key(|x| x.gpu_count);
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].hourly_usd, 0.35);
        assert!(l[0].flags.contains(&ListingFlag::LowReliability));
        assert_eq!(l[1].gpu_count, 8);
        assert!(
            (l[1].vram_per_gpu_gib - 24.0).abs() < 0.1,
            "per GPU, not summed"
        );
    }

    #[test]
    fn machines_without_verification_are_left_out() {
        // Regression: a "deverified" RTX 4090 at $0.07 per hour, running at a
        // tenth of its speed, used to be the recommendation.
        let v = serde_json::json!({"offers":[
            {"gpu_name":"RTX 4090","dph_total":0.068,"rentable":true,"reliability2":0.96,"gpu_ram":24564,"num_gpus":1,"verification":"deverified"},
            {"gpu_name":"RTX 4090","dph_total":0.32,"rentable":true,"reliability2":0.98,"gpu_ram":24564,"num_gpus":1,"verification":"unverified"},
            {"gpu_name":"RTX 4090","dph_total":0.44,"rentable":true,"reliability2":0.99,"gpu_ram":24564,"num_gpus":1,"verification":"verified"}
        ]});
        let l = parse(&v).unwrap();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].hourly_usd, 0.44);
    }

    #[test]
    fn one_failed_request_does_not_hide_the_others() {
        let offers = |n: u32| Ok(serde_json::json!({"offers": vec![1; n as usize]}));
        let failed = || Err(anyhow::anyhow!("HTTP 429"));
        let merged = merge(vec![offers(2), failed(), offers(3)]).unwrap();
        assert_eq!(merged["offers"].as_array().unwrap().len(), 5);
        assert!(merge(vec![failed(), failed()]).is_err());
    }
}
