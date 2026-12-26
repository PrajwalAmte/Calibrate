//! Cloud GPU pricing: live provider APIs, an on-disk cache, or a local file.

mod lambda;
mod runpod;
mod vastai;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::plan::{GpuListing, SkippedProvider};

const DEFAULT_CACHE_TTL_SECS: u64 = 15 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Provider {
    RunPod,
    Lambda,
    VastAi,
}

impl Provider {
    const ALL: [Self; 3] = [Self::RunPod, Self::Lambda, Self::VastAi];

    /// On the command line, in the config file and in cache file names.
    fn id(self) -> &'static str {
        match self {
            Self::RunPod => "runpod",
            Self::Lambda => "lambda",
            Self::VastAi => "vastai",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::RunPod => "RunPod",
            Self::Lambda => "Lambda",
            Self::VastAi => "Vast.ai",
        }
    }

    fn parse(name: &str) -> Result<Self> {
        match name.trim().to_lowercase().as_str() {
            "runpod" => Ok(Self::RunPod),
            "lambda" | "lambdalabs" | "lambda-labs" => Ok(Self::Lambda),
            "vastai" | "vast.ai" | "vast" => Ok(Self::VastAi),
            _ => bail!(
                "unknown provider '{name}' (valid: {})",
                Self::ALL.map(Self::id).join(", ")
            ),
        }
    }

    async fn fetch(self) -> Result<Vec<GpuListing>> {
        match self {
            Self::RunPod => runpod::fetch_listings().await,
            Self::Lambda => lambda::fetch_listings().await,
            Self::VastAi => vastai::fetch_listings().await,
        }
    }

    fn cache_path(self) -> Option<PathBuf> {
        let dirs = directories::ProjectDirs::from("", "", "calibrate")?;
        Some(dirs.cache_dir().join(format!("prices-{}.json", self.id())))
    }

    /// The last prices fetched and their age in seconds.
    fn cached(self) -> Option<(Vec<GpuListing>, u64)> {
        let json = std::fs::read_to_string(self.cache_path()?).ok()?;
        let cache: CacheEntry = serde_json::from_str(&json).ok()?;
        Some((cache.listings, now().saturating_sub(cache.fetched_at_unix)))
    }

    /// Without a writable cache directory the next run fetches again.
    fn write_cache(self, listings: &[GpuListing]) -> Option<()> {
        let path = self.cache_path()?;
        std::fs::create_dir_all(path.parent()?).ok()?;
        let json = serde_json::to_string(&CacheEntry {
            fetched_at_unix: now(),
            listings: listings.to_vec(),
        });
        std::fs::write(path, json.ok()?).ok()
    }

    fn note(self, reason: String) -> SkippedProvider {
        SkippedProvider {
            name: self.display_name().into(),
            reason,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct CacheEntry {
    fetched_at_unix: u64,
    listings: Vec<GpuListing>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Load listings from a JSON file. See `docs/configuration.md` for the format.
pub fn load_prices_file(path: &Path) -> Result<Vec<GpuListing>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    crate::plan::parse_listings(&text).with_context(|| path.display().to_string())
}

/// Result of a pricing lookup.
pub struct Prices {
    pub listings: Vec<GpuListing>,
    /// Providers without prices, or with old ones, and why.
    pub skipped: Vec<SkippedProvider>,
    /// "live", "cache", "live+cache" or "file".
    pub source: String,
}

/// Prices from the providers named in `filter` (default: all), fetched at the
/// same time. Recent cached prices are used unless `refresh` is set, and older
/// ones when a provider cannot be reached: one failure never hides the others.
pub async fn fetch_all(filter: Option<&[String]>, refresh: bool) -> Result<Prices> {
    let settings = crate::config::get();
    let max_age = settings
        .file
        .plan
        .price_cache_ttl_secs
        .unwrap_or(DEFAULT_CACHE_TTL_SECS);
    let mut wanted = Vec::new();
    match filter {
        Some(names) => {
            for name in names {
                let provider = Provider::parse(name)?;
                if !wanted.contains(&provider) {
                    wanted.push(provider);
                }
            }
        }
        None => wanted.extend(Provider::ALL),
    }

    let (mut listings, mut skipped) = (Vec::new(), Vec::new());
    let (mut used_live, mut used_cache) = (false, false);
    let mut fetching = Vec::new();
    for provider in wanted {
        let cached = provider.cached();
        if settings.offline {
            match cached {
                Some((cached, age)) => {
                    used_cache = true;
                    if age > DEFAULT_CACHE_TTL_SECS {
                        let hours = age / 3600;
                        skipped.push(provider.note(format!("offline — prices are {hours} h old")));
                    }
                    listings.extend(cached);
                }
                None => skipped
                    .push(provider.note("offline and no cached prices — use --prices-file".into())),
            }
            continue;
        }
        match cached.filter(|(_, age)| !refresh && *age <= max_age) {
            Some((cached, _)) => {
                used_cache = true;
                listings.extend(cached);
            }
            None => fetching.push((provider, tokio::spawn(provider.fetch()))),
        }
    }
    for (provider, task) in fetching {
        match task.await.unwrap_or_else(|e| Err(e.into())) {
            Ok(fetched) => {
                used_live = true;
                provider.write_cache(&fetched);
                listings.extend(fetched);
            }
            Err(e) => match provider.cached() {
                Some((cached, age)) => {
                    used_cache = true;
                    let minutes = age / 60;
                    skipped.push(provider.note(format!(
                        "{e:#} — using cached prices from {minutes} min ago"
                    )));
                    listings.extend(cached);
                }
                None => skipped.push(provider.note(format!("{e:#}"))),
            },
        }
    }
    let source = match (used_live, used_cache) {
        (true, true) => "live+cache",
        (false, true) => "cache",
        _ => "live",
    };
    Ok(Prices {
        listings,
        skipped,
        source: source.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_aliases() {
        assert_eq!(Provider::parse("Vast.ai").unwrap(), Provider::VastAi);
        assert_eq!(Provider::parse(" LAMBDA").unwrap(), Provider::Lambda);
        for provider in Provider::ALL {
            assert_eq!(Provider::parse(provider.id()).unwrap(), provider);
        }
    }

    #[test]
    fn prices_file_formats_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.json");
        std::fs::write(
            &a,
            r#"[{"provider":"onprem","gpu_model":"H100 SXM","gpu_count":8,"vram_per_gpu_gib":80,"hourly_usd":20.0}]"#,
        )
        .unwrap();
        let l = load_prices_file(&a).unwrap();
        assert_eq!(l[0].gpu_count, 8);
        let b = dir.path().join("b.json");
        std::fs::write(
            &b,
            r#"{"listings":[{"provider":"x","gpu_model":"L4","vram_per_gpu_gib":24,"hourly_usd":0.5}]}"#,
        )
        .unwrap();
        assert_eq!(load_prices_file(&b).unwrap().len(), 1);
        let c = dir.path().join("c.json");
        std::fs::write(
            &c,
            r#"[{"provider":"x","gpu_model":"L4","vram_per_gpu_gib":0,"hourly_usd":0.5}]"#,
        )
        .unwrap();
        assert!(load_prices_file(&c).is_err());
    }

    #[tokio::test]
    async fn unknown_provider_is_an_error() {
        let result = fetch_all(Some(&["aws".to_string()]), false).await;
        let error = result.err().unwrap().to_string();
        assert_eq!(
            error,
            "unknown provider 'aws' (valid: runpod, lambda, vastai)"
        );
    }
}
