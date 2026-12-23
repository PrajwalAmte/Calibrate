//! The planner behind a web page: JSON in, JSON out.
//!
//! The page does all fetching (model metadata, prices) and passes the results
//! in. The interface is three plain exports, so no binding generator is needed:
//! `alloc` a buffer, write the request into it, call `plan`, read the reply,
//! `dealloc` it. See `site/app.js`.

use anyhow::{bail, Result};
use calibrate_core::gpu_specs::SpecDb;
use calibrate_core::plan::model::{infer_spec_from_params, HfConfig, ModelSpec, ParamSource};
use calibrate_core::plan::{
    build_report, parse_listings, vram::estimator::validate, Availability, PlanParams, PlanReport,
    TrainingSetup,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Request {
    model: Model,
    setup: TrainingSetup,
    dataset_rows: Option<u64>,
    epochs: u32,
    /// Share of peak, 0–1.
    utilization: Option<f64>,
    budget: Option<f64>,
    /// The text of a price list, in the `--prices-file` format.
    prices: String,
    /// RFC 3339. WebAssembly has no clock of its own.
    now: String,
}

#[derive(Deserialize)]
struct Model {
    id: String,
    /// Typed in by the user, in billions. Wins over the Hub's count.
    params_b: Option<f64>,
    /// `safetensors.total` from the Hugging Face API.
    hub_params: Option<u64>,
    /// The text of the model's `config.json`, when it is public.
    config: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Reply {
    Report(Box<PlanReport>),
    Error(String),
}

fn resolve(m: &Model) -> Result<ModelSpec> {
    let typed = m.params_b.map(|b| (b * 1e9, ParamSource::Override));
    let exact = typed.or(m
        .hub_params
        .map(|n| (n as f64, ParamSource::HubSafetensors)));
    if exact.is_some_and(|(n, _)| !n.is_finite() || n <= 0.0) {
        bail!("the parameter count must be above zero");
    }
    match (&m.config, exact) {
        (Some(c), _) => Ok(HfConfig::from_json(c)?.effective().into_spec(&m.id, exact)),
        (None, Some((n, source))) => Ok(infer_spec_from_params(&m.id, n / 1e9, source)),
        (None, None) => bail!("the size of this model is unknown"),
    }
}

fn report(request: &[u8]) -> Result<PlanReport> {
    let r: Request = serde_json::from_slice(request)?;
    if r.setup.seq_len == 0 || r.setup.micro_batch == 0 || r.epochs == 0 {
        bail!("sequence length, batch size and epochs must be at least 1");
    }
    validate(&r.setup)?;
    Ok(build_report(
        &resolve(&r.model)?,
        &r.setup,
        &PlanParams {
            dataset_rows: r.dataset_rows,
            epochs: r.epochs,
            utilization: r.utilization,
            budget: r.budget,
            availability: Availability::Flexible,
            generated_at: r.now,
        },
        parse_listings(&r.prices)?,
        vec![],
        "file".into(),
        &SpecDb::builtin(),
    ))
}

fn reply(request: &[u8]) -> Vec<u8> {
    let reply = match report(request) {
        Ok(r) => Reply::Report(Box::new(r)),
        Err(e) => Reply::Error(format!("{e:#}")),
    };
    serde_json::to_vec(&reply).expect("a report is always valid JSON")
}

/// A buffer of `len` bytes for the request.
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Free a buffer from `alloc` or `plan`.
///
/// # Safety
/// `ptr` and `len` must describe a buffer from this module that is not yet freed.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
}

/// Plan the request in the buffer. The reply's address is in the upper 32 bits
/// of the result and its length in the lower 32.
///
/// # Safety
/// `ptr` and `len` must describe an initialised buffer from `alloc`.
#[no_mangle]
pub unsafe extern "C" fn plan(ptr: *const u8, len: usize) -> u64 {
    let out = reply(std::slice::from_raw_parts(ptr, len)).into_boxed_slice();
    let n = out.len() as u64;
    let address = Box::into_raw(out).cast::<u8>() as usize as u64;
    (address << 32) | n
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn ask(change: impl FnOnce(&mut Value)) -> Value {
        let mut r = json!({
            "model": {"id": "a/b", "hub_params": 7_615_616_512u64},
            "setup": {"method": "lora", "optimizer_lib": "none", "quantization": "None",
                      "micro_batch": 1, "seq_len": 2048},
            "dataset_rows": 50_000, "epochs": 1,
            "prices": r#"[{"provider":"p","gpu_model":"RTX 4090","vram_per_gpu_gib":24,"hourly_usd":0.44}]"#,
            "now": "2026-01-01T00:00:00Z",
        });
        change(&mut r);
        serde_json::from_slice(&reply(r.to_string().as_bytes())).unwrap()
    }

    #[test]
    fn plans_from_a_parameter_count_alone() {
        let v = ask(|_| {});
        let r = &v["report"];
        assert_eq!(r["generated_at"], "2026-01-01T00:00:00Z");
        assert_eq!(r["workload"]["model"]["architecture_estimated"], true);
        assert_eq!(r["workload"]["model"]["param_source"], "hub_safetensors");
        assert!(r["listings"][0]["cost_range"]["low_usd"].as_f64().unwrap() > 1.0);
        assert!(r["recommendation"]["rationale"].is_string());
    }

    #[test]
    fn config_gives_the_architecture_and_a_typed_count_wins() {
        let v = ask(|r| {
            r["model"]["config"] = json!(
                r#"{"model_type":"qwen2","hidden_size":3584,"num_hidden_layers":28,
                    "num_attention_heads":28,"num_key_value_heads":4,"vocab_size":152064}"#
            );
            r["model"]["params_b"] = json!(3.5);
        });
        let m = &v["report"]["workload"]["model"];
        assert_eq!(m["architecture_estimated"], false);
        assert_eq!(m["num_layers"], 28);
        assert_eq!(m["param_source"], "override");
        assert_eq!(m["param_count_b"], 3.5);
    }

    #[test]
    fn problems_come_back_as_messages() {
        for (change, expected) in [
            (json!({"model": {"id": "a/b"}}), "unknown"),
            (json!({"model": {"id": "a/b", "params_b": 0}}), "above zero"),
            (
                json!({"model": {"id": "a/b", "config": "[]"}}),
                "JSON object",
            ),
            (json!({"prices": "{}"}), "GPU listings"),
            (json!({"epochs": 0}), "at least 1"),
        ] {
            let v = ask(|r| {
                for (k, x) in change.as_object().unwrap() {
                    r[k] = x.clone();
                }
            });
            let e = v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("{change}: {v}"));
            assert!(e.contains(expected), "{change}: {e}");
        }
        assert!(String::from_utf8(reply(b"nonsense"))
            .unwrap()
            .contains("error"));
    }
}
