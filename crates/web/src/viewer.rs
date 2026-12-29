//! `report`: a recording in, the same page as `calibrate report` out.

use anyhow::{anyhow, Context, Result};
use calibrate_core::gpu_specs::SpecDb;
use calibrate_core::report::{html, read, TraceOptions};
use serde::{Deserialize, Serialize};

use crate::{hand_over, reply};

/// The first line of a report request. The recording follows it as it is.
#[derive(Deserialize)]
struct ReportRequest {
    title: String,
}

#[derive(Serialize)]
struct Page {
    html: String,
    /// What the reader should know about the file.
    note: Option<String>,
}

fn session_page(request: &[u8]) -> Result<Page> {
    let end = request.iter().position(|b| *b == b'\n');
    let (options, recording) = request.split_at(end.context("no recording in the request")?);
    let r: ReportRequest = serde_json::from_slice(options)?;
    let loaded = read(&recording[1..], TraceOptions::default(), SpecDb::builtin)
        // The reason alone: the JSON parser's details would not help on a page.
        .map_err(|e| anyhow!("{e}"))?;
    Ok(Page {
        html: html::render(&loaded.recording, &r.title)?,
        note: loaded.note,
    })
}

/// Turn the recording in the buffer into a report page. See `hand_over` for the
/// result.
///
/// # Safety
/// `ptr` and `len` must describe an initialised buffer from `alloc`.
#[no_mangle]
pub unsafe extern "C" fn report(ptr: *const u8, len: usize) -> u64 {
    hand_over(reply(session_page(std::slice::from_raw_parts(ptr, len))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn a_recording_becomes_a_page() {
        let ask = |request: &[u8]| -> Value {
            serde_json::from_slice(&reply(session_page(request))).unwrap()
        };
        let mut request = br#"{"title":"my run"}"#.to_vec();
        request.push(b'\n');
        request.extend(include_bytes!(
            "../../../tests/fixtures/dataloader_bound.jsonl"
        ));
        let v = ask(&request);
        let page = v["report"]["html"].as_str().unwrap();
        assert!(page.contains(r#""title":"my run""#) && page.contains("Input pipeline"));
        assert_eq!(v["report"]["note"], Value::Null);

        for (request, expected) in [
            (
                &b"{\"title\":\"x\"}\nhello"[..],
                "not a calibrate recording",
            ),
            (b"{\"title\":\"x\"}\n", "nothing was recorded in it"),
            (b"{\"title\":\"x\"}", "no recording"),
        ] {
            let e = ask(request)["error"].as_str().unwrap().to_string();
            assert!(e.starts_with(expected), "{e}");
        }
    }
}
