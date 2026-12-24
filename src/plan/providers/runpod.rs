use anyhow::{bail, Result};
use serde::Deserialize;

use crate::plan::{AvailabilityStatus, GpuListing, ListingFlag};

const ENDPOINT: &str = "https://api.runpod.io/graphql";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GpuType {
    display_name: Option<String>,
    id: String,
    memory_in_gb: Option<f64>,
    /// Secure Cloud on-demand price per GPU-hour.
    secure_price: Option<f64>,
    /// Community Cloud on-demand price per GPU-hour (third-party hosts).
    community_price: Option<f64>,
    /// Whether each cloud sells this card. RunPod sends a price either way,
    /// often a placeholder of $0.50.
    secure_cloud: Option<bool>,
    community_cloud: Option<bool>,
    secure_stock: Option<Stock>,
    community_stock: Option<Stock>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Stock {
    /// "High", "Medium" or "Low"; null when none is free.
    stock_status: Option<String>,
}

impl Stock {
    fn is_empty(&self) -> bool {
        self.stock_status
            .as_deref()
            .is_none_or(|s| s.eq_ignore_ascii_case("none"))
    }
}

/// Stock is asked for each cloud. Without `secureCloud`, RunPod gives the stock
/// of either cloud with the lower of the two prices.
const QUERY: &str = "{ gpuTypes {
    id displayName memoryInGb securePrice communityPrice secureCloud communityCloud
    secureStock: lowestPrice(input: {gpuCount: 1, secureCloud: true}) { stockStatus }
    communityStock: lowestPrice(input: {gpuCount: 1, secureCloud: false}) { stockStatus }
} }";

pub async fn fetch_listings() -> Result<Vec<GpuListing>> {
    let settings = crate::config::get();
    let client = crate::net::client(None)?;
    let mut req = client
        .post(ENDPOINT)
        .json(&serde_json::json!({ "query": QUERY }));
    if let Some(k) = &settings.runpod_api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await?.error_for_status()?;
    let v: serde_json::Value = resp.json().await?;
    parse(&v)
}

pub fn parse(v: &serde_json::Value) -> Result<Vec<GpuListing>> {
    if let Some(errs) = v.get("errors").and_then(|e| e.as_array()) {
        if v.get("data").is_none_or(|d| d.is_null()) {
            let msg = errs
                .first()
                .and_then(|e| e["message"].as_str())
                .unwrap_or("unknown error");
            bail!("RunPod API error: {msg}");
        }
    }
    let types: Vec<GpuType> = serde_json::from_value(v["data"]["gpuTypes"].clone())
        .map_err(|e| anyhow::anyhow!("unexpected RunPod response shape: {e}"))?;
    let mut out = Vec::new();
    for g in types {
        let Some(vram) = g.memory_in_gb.filter(|v| *v > 0.0) else {
            continue;
        };
        let name = g.display_name.filter(|s| !s.is_empty()).unwrap_or(g.id);
        let mut offer = |model: String, price: Option<f64>, stock: Option<Stock>, flags| {
            let Some(hourly_usd) = price.filter(|p| *p > 0.0) else {
                return;
            };
            let mut listing = GpuListing {
                provider: "RunPod".into(),
                gpu_model: model,
                gpu_count: 1,
                vram_per_gpu_gib: vram,
                hourly_usd,
                availability: AvailabilityStatus::Available,
                flags,
            };
            // No answer about stock is not the same as no stock.
            if stock.is_some_and(|s| s.is_empty()) {
                listing.availability = AvailabilityStatus::Unavailable;
                listing.flags.push(ListingFlag::CurrentlyUnavailable);
            }
            out.push(listing);
        };
        if g.secure_cloud == Some(true) {
            offer(name.clone(), g.secure_price, g.secure_stock, vec![]);
        }
        if g.community_cloud == Some(true) {
            offer(
                format!("{name} (community)"),
                g.community_price,
                g.community_stock,
                vec![ListingFlag::CommunityCloud],
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_secure_and_community() {
        let v = serde_json::json!({"data":{"gpuTypes":[
            {"id":"NVIDIA H100 80GB HBM3","displayName":"H100 SXM","memoryInGb":80,"securePrice":2.99,"communityPrice":2.69,"secureCloud":true,"communityCloud":true},
            {"id":"x","displayName":"Ghost","memoryInGb":0,"securePrice":1.0,"secureCloud":true},
            {"id":"y","displayName":"NoPrice","memoryInGb":24,"securePrice":null,"communityPrice":null,"secureCloud":true,"communityCloud":true}
        ]}});
        let l = parse(&v).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].gpu_model, "H100 SXM");
        assert!(l[1].flags.contains(&ListingFlag::CommunityCloud));
        assert!(
            !l[1].flags.contains(&ListingFlag::Spot),
            "community cloud is not spot"
        );
    }

    #[test]
    fn skips_prices_of_cards_a_cloud_does_not_sell() {
        let v = serde_json::json!({"data":{"gpuTypes":[
            {"id":"AMD Instinct MI300X OAM","displayName":"MI300X","memoryInGb":192,"securePrice":2.39,"communityPrice":0.5,"secureCloud":true,"communityCloud":false},
            {"id":"NVIDIA GeForce RTX 4080","displayName":"RTX 4080","memoryInGb":16,"securePrice":0.5,"communityPrice":0.27,"secureCloud":false,"communityCloud":true}
        ]}});
        let l: Vec<_> = parse(&v)
            .unwrap()
            .into_iter()
            .map(|l| (l.gpu_model, l.hourly_usd))
            .collect();
        assert_eq!(
            l,
            [
                ("MI300X".into(), 2.39),
                ("RTX 4080 (community)".into(), 0.27)
            ]
        );
    }

    #[test]
    fn marks_sold_out_cards_per_cloud() {
        let v = serde_json::json!({"data":{"gpuTypes":[
            {"id":"b200","displayName":"B200","memoryInGb":180,"securePrice":8.99,"communityPrice":5.98,"secureCloud":true,"communityCloud":true,
             "secureStock":{"stockStatus":"High"},"communityStock":{"stockStatus":null}},
            {"id":"3090","displayName":"RTX 3090","memoryInGb":24,"securePrice":0.5,"communityPrice":0.22,"secureCloud":true,"communityCloud":true,
             "secureStock":{"stockStatus":"None"},"communityStock":{"stockStatus":"Low"}},
            {"id":"l4","displayName":"L4","memoryInGb":24,"securePrice":0.69,"secureCloud":true,"secureStock":null}
        ]}});
        let l: Vec<_> = parse(&v)
            .unwrap()
            .into_iter()
            .map(|l| {
                let sold_out = l.flags.contains(&ListingFlag::CurrentlyUnavailable);
                assert_eq!(sold_out, l.availability == AvailabilityStatus::Unavailable);
                (l.gpu_model, sold_out)
            })
            .collect();
        assert_eq!(
            l,
            [
                ("B200".into(), false),
                ("B200 (community)".into(), true),
                ("RTX 3090".into(), true),
                ("RTX 3090 (community)".into(), false),
                ("L4".into(), false)
            ]
        );
    }

    #[test]
    fn surfaces_api_errors() {
        let v = serde_json::json!({"errors":[{"message":"rate limited"}],"data":null});
        assert!(parse(&v).unwrap_err().to_string().contains("rate limited"));
    }
}
