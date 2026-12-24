//! The self-contained HTML report: a fixed template plus the summary as JSON.

use anyhow::Result;

use super::Summary;

const TEMPLATE: &str = include_str!("../../../../assets/report.html");
const PLACEHOLDER: &str = "__CALIBRATE_DATA__";

#[derive(serde::Serialize)]
struct Page<'a> {
    title: &'a str,
    summary: &'a Summary,
}

pub fn render(summary: &Summary, title: &str) -> Result<String> {
    // The JSON sits inside a <script> element, where "</script>" in any string
    // would end it. Escaping every "<" rules that out; the page then inserts
    // all strings as text, never as markup.
    let data = serde_json::to_string(&Page { title, summary })?.replace('<', "\\u003c");
    Ok(TEMPLATE.replacen(PLACEHOLDER, &data, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_specs::SpecDb;
    use crate::report::{read, TraceOptions};

    #[test]
    fn embeds_data_safely_and_needs_nothing_from_the_network() {
        let trace: &[u8] = include_bytes!("../../../../tests/fixtures/hooked_instrumented.jsonl");
        let mut s = read(trace, TraceOptions::default(), SpecDb::builtin)
            .unwrap()
            .summary;
        s.gpu_name = "</script><script>alert(1)</script>".into();
        let page = render(&s, "<b>t</b>").unwrap();
        assert!(!page.contains(PLACEHOLDER));
        assert!(!page.contains("<script>alert"), "injected markup");
        assert!(page.contains("\\u003c/script>"));
        for external in ["http://", "https://", "src=", "@import", "url("] {
            let allowed = page.matches("http://www.w3.org/2000/svg").count();
            let found = page.matches(external).count();
            assert!(
                found == 0 || (external == "http://" && found == allowed),
                "report must not load anything: {external}"
            );
        }
    }
}
