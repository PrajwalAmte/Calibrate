//! Resolve a model ID or local path to a [`ModelSpec`].
//!
//! Parameter counts come, in order of preference, from `--params-b`, the
//! Hugging Face Hub's safetensors metadata (exact, and public even for gated
//! repositories), local `.safetensors` headers (exact), or a formula over
//! `config.json` that accounts for GQA, gated MLPs, vocabulary embeddings and
//! mixture-of-experts layers.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use reqwest::StatusCode;

use super::model::{infer_spec_from_params, HfConfig, ModelSpec, ParamSource};

/// Sum tensor element counts from a `.safetensors` file header (exact).
fn safetensors_param_count(path: &Path) -> Result<u64> {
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

/// The total of a model directory; `None` without readable weights.
fn local_param_count(dir: &Path) -> Option<u64> {
    let counts: Vec<u64> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .map(|path| safetensors_param_count(&path).ok())
        .collect::<Option<_>>()?;
    (!counts.is_empty()).then(|| counts.iter().sum())
}

/// A known parameter count and where it came from.
type Known = Option<(f64, ParamSource)>;

/// `params_b` is `--params-b`: it needs no network and beats every other source.
pub async fn resolve(model_id: &str, params_b: Option<f64>) -> Result<ModelSpec> {
    let known: Known = params_b.map(|billions| (billions * 1e9, ParamSource::Override));
    if Path::new(model_id).exists() {
        resolve_local(model_id, known)
    } else if crate::config::get().offline {
        estimated(model_id, known).with_context(|| {
            format!(
                "--offline is set: pass a local model directory or `--params-b <BILLIONS>` \
                 for '{model_id}'"
            )
        })
    } else {
        resolve_hub(model_id, known).await
    }
}

/// The architecture guessed from the parameter count, if that is known.
fn estimated(model_id: &str, known: Known) -> Option<ModelSpec> {
    known.map(|(count, source)| infer_spec_from_params(model_id, count / 1e9, source))
}

/// `path` is a model directory or its `config.json`.
fn resolve_local(path: &str, known: Known) -> Result<ModelSpec> {
    let model = Path::new(path);
    let (dir, config) = if model.is_dir() {
        (model, model.join("config.json"))
    } else {
        let parent = model.parent().filter(|p| !p.as_os_str().is_empty());
        (parent.unwrap_or(Path::new(".")), model.to_path_buf())
    };
    if !config.exists() {
        return estimated(path, known)
            .with_context(|| format!("{path} has no config.json — pass `--params-b <BILLIONS>`"));
    }
    let text = std::fs::read_to_string(&config)
        .with_context(|| format!("reading {}", config.display()))?;
    let parsed =
        HfConfig::from_json(&text).with_context(|| format!("parsing {}", config.display()))?;
    let known = known.or_else(|| {
        local_param_count(dir).map(|count| (count as f64, ParamSource::LocalSafetensors))
    });
    Ok(parsed.effective().into_spec(path, known))
}

async fn resolve_hub(model_id: &str, mut known: Known) -> Result<ModelSpec> {
    let client = crate::net::client(None)?;
    let base = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let get = |path: String| {
        let request = client.get(format!("{base}/{path}"));
        match &crate::config::get().hf_token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
        .send()
    };

    // 1. The exact parameter count, which is public even for gated models.
    if known.is_none() {
        let response = get(format!("api/models/{model_id}")).await.map_err(|e| {
            anyhow!(
                "could not reach the Hugging Face Hub ({e}). Pass `--params-b <BILLIONS>`, \
                 a local model path, or set HTTPS_PROXY if you are behind a proxy."
            )
        })?;
        if response.status() == StatusCode::NOT_FOUND {
            bail!(
                "model '{model_id}' does not exist on the Hugging Face Hub (or is private — \
                 set HF_TOKEN). Check the ID or pass a local path."
            );
        }
        if response.status().is_success() {
            let info: serde_json::Value = response.json().await.unwrap_or_default();
            known = info["safetensors"]["total"]
                .as_u64()
                .filter(|count| *count > 0)
                .map(|count| (count as f64, ParamSource::HubSafetensors));
        }
    }

    // 2. The architecture, which needs a token for gated models. With a known
    //    count a guess will do.
    let problem = match get(format!("{model_id}/resolve/main/config.json")).await {
        Ok(response) if response.status().is_success() => {
            let config = HfConfig::from_json(&response.text().await?)
                .with_context(|| format!("parsing config.json for {model_id}"))?;
            return Ok(config.effective().into_spec(model_id, known));
        }
        Ok(response) => match response.status() {
            status @ (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) => {
                if known.is_some() {
                    tracing::warn!(
                        "config.json for '{model_id}' is gated — architecture estimated from the \
                         parameter count. Set HF_TOKEN (and accept the licence) for exact figures."
                    );
                }
                format!(
                    "'{model_id}' is gated or private (HTTP {status}). Accept its licence on \
                     huggingface.co and set HF_TOKEN, or pass `--params-b <BILLIONS>`."
                )
            }
            status => format!(
                "could not fetch config.json for '{model_id}' (HTTP {status}). \
                 Pass `--params-b <BILLIONS>`."
            ),
        },
        Err(e) => {
            format!("could not reach the Hugging Face Hub ({e}). Pass `--params-b <BILLIONS>`.")
        }
    };
    estimated(model_id, known).context(problem)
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
        assert_eq!(local_param_count(dir.path()), Some(42));
        let rt = tokio::runtime::Runtime::new().unwrap();
        let spec = rt
            .block_on(resolve(dir.path().to_str().unwrap(), None))
            .unwrap();
        assert_eq!(spec.param_source, ParamSource::LocalSafetensors);
        assert!((spec.param_count_b - 42e-9).abs() < 1e-15);
    }
}
