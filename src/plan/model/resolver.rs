//! Resolve a model ID or local path to a [`ModelSpec`].
//!
//! Parameter counts come, in order of preference, from `--params-b`, the
//! Hugging Face Hub's safetensors metadata (exact, and public even for gated
//! repositories), local `.safetensors` headers (exact), or a formula over
//! `config.json` that accounts for GQA, gated MLPs, vocabulary embeddings and
//! mixture-of-experts layers.

use std::path::Path;

use anyhow::{bail, Context, Result};
use reqwest::StatusCode;

use super::{infer_spec_from_params, HfConfig, ModelSpec, ParamSource};

/// Sum tensor element counts from a `.safetensors` file header (exact).
pub fn safetensors_param_count(path: &Path) -> Result<u64> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    if n == 0 || n > 100 * 1024 * 1024 {
        bail!(
            "{}: implausible safetensors header size {n}",
            path.display()
        );
    }
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header)?;
    let v: serde_json::Value = serde_json::from_slice(&header)
        .with_context(|| format!("{}: invalid safetensors header", path.display()))?;
    let obj = v
        .as_object()
        .context("safetensors header is not an object")?;
    let mut total = 0u64;
    for (name, t) in obj {
        if name == "__metadata__" {
            continue;
        }
        let shape = t["shape"].as_array().context("tensor without shape")?;
        total += shape
            .iter()
            .map(|d| d.as_u64().unwrap_or(0))
            .product::<u64>();
    }
    Ok(total)
}

fn local_safetensors_total(dir: &Path) -> Option<u64> {
    let mut total = 0u64;
    let mut any = false;
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "safetensors") {
            total += safetensors_param_count(&p).ok()?;
            any = true;
        }
    }
    any.then_some(total)
}

pub async fn resolve(model_id: &str, params_b_override: Option<f64>) -> Result<ModelSpec> {
    let ov = params_b_override.map(|p| (p * 1e9, ParamSource::Override));

    // Local directory or config file.
    let local = Path::new(model_id);
    if local.exists() {
        let (dir, cfg_path) = if local.is_dir() {
            (local.to_path_buf(), local.join("config.json"))
        } else {
            (
                local.parent().unwrap_or(Path::new(".")).to_path_buf(),
                local.to_path_buf(),
            )
        };
        if cfg_path.exists() {
            let cfg = HfConfig::from_json(
                &std::fs::read_to_string(&cfg_path)
                    .with_context(|| format!("reading {}", cfg_path.display()))?,
            )
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
            let exact = ov.or_else(|| {
                local_safetensors_total(&dir).map(|t| (t as f64, ParamSource::LocalSafetensors))
            });
            return Ok(cfg.effective().into_spec(model_id, exact));
        }
        if let Some((t, s)) = ov {
            return Ok(infer_spec_from_params(model_id, t / 1e9, s));
        }
        bail!(
            "{} has no config.json — pass `--params-b <BILLIONS>`",
            local.display()
        );
    }

    let settings = crate::config::get();
    if settings.offline {
        if let Some((t, s)) = ov {
            return Ok(infer_spec_from_params(model_id, t / 1e9, s));
        }
        bail!(
            "--offline is set: pass a local model directory or `--params-b <BILLIONS>` for '{model_id}'"
        );
    }

    let client = crate::net::client(None)?;
    let auth = |rb: reqwest::RequestBuilder| match &settings.hf_token {
        Some(t) => rb.bearer_auth(t),
        None => rb,
    };
    let base = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());

    // 1. Exact parameter count from the Hub API (public even for gated repos).
    let mut exact = ov;
    if exact.is_none() {
        let url = format!("{base}/api/models/{model_id}");
        match auth(client.get(&url)).send().await {
            Ok(r) if r.status().is_success() => {
                if let Ok(v) = r.json::<serde_json::Value>().await {
                    if let Some(t) = v["safetensors"]["total"].as_u64().filter(|t| *t > 0) {
                        exact = Some((t as f64, ParamSource::HubSafetensors));
                    }
                }
            }
            Ok(r) if r.status() == StatusCode::NOT_FOUND => bail!(
                "model '{model_id}' does not exist on the Hugging Face Hub (or is private — \
                 set HF_TOKEN). Check the ID or pass a local path."
            ),
            Ok(r) => tracing::debug!("HF API {url}: {}", r.status()),
            Err(e) => {
                if exact.is_none() {
                    bail!(
                        "could not reach the Hugging Face Hub ({e}). Pass `--params-b <BILLIONS>`, \
                         a local model path, or set HTTPS_PROXY if you are behind a proxy."
                    );
                }
            }
        }
    }

    // 2. Architecture from config.json (needs a token for gated repos).
    let url = format!("{base}/{model_id}/resolve/main/config.json");
    match auth(client.get(&url)).send().await {
        Ok(r) if r.status().is_success() => {
            let text = r.text().await?;
            let cfg = HfConfig::from_json(&text)
                .with_context(|| format!("parsing config.json for {model_id}"))?;
            Ok(cfg.effective().into_spec(model_id, exact))
        }
        Ok(r) if matches!(r.status(), StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) => {
            match exact {
                Some((t, s)) => {
                    tracing::warn!(
                        "config.json for '{model_id}' is gated — architecture estimated from the \
                         parameter count. Set HF_TOKEN (and accept the licence) for exact figures."
                    );
                    Ok(infer_spec_from_params(model_id, t / 1e9, s))
                }
                None => bail!(
                    "'{model_id}' is gated or private (HTTP {}). Accept its licence on \
                     huggingface.co and set HF_TOKEN, or pass `--params-b <BILLIONS>`.",
                    r.status()
                ),
            }
        }
        Ok(r) => match exact {
            Some((t, s)) => Ok(infer_spec_from_params(model_id, t / 1e9, s)),
            None => bail!(
                "could not fetch config.json for '{model_id}' (HTTP {}). Pass `--params-b <BILLIONS>`.",
                r.status()
            ),
        },
        Err(e) => match exact {
            Some((t, s)) => Ok(infer_spec_from_params(model_id, t / 1e9, s)),
            None => bail!("could not reach the Hugging Face Hub ({e}). Pass `--params-b <BILLIONS>`."),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_header_is_counted_exactly() {
        let dir = tempfile::tempdir().unwrap();
        let header = br#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},"b":{"dtype":"BF16","shape":[10],"data_offsets":[64,84]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend(vec![0u8; 84]);
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"llama","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1}"#,
        )
        .unwrap();
        assert_eq!(local_safetensors_total(dir.path()), Some(42));
        let rt = tokio::runtime::Runtime::new().unwrap();
        let spec = rt
            .block_on(resolve(dir.path().to_str().unwrap(), None))
            .unwrap();
        assert_eq!(spec.param_source, ParamSource::LocalSafetensors);
        assert!((spec.param_count_b - 42e-9).abs() < 1e-15);
    }
}
