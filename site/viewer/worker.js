// Turns one recording into a report, away from the page so that a large file
// does not freeze it. The page ends the worker afterwards, which frees its memory.

import { load } from "../calibrate.js";

// Never an old copy: it must match the page. An unchanged file is not sent again.
const code = fetch("calibrate.wasm", { cache: "no-cache" }).then((r) => {
  if (!r.ok) throw new TypeError(`HTTP ${r.status}`);
  return r.arrayBuffer();
});
code.catch(() => {}); // reported when a file needs it

function reason(e) {
  if (e instanceof WebAssembly.RuntimeError || e instanceof RangeError) {
    return "it is too large for this browser; use `calibrate report` on the command line";
  }
  if (e instanceof DOMException) return "the browser cannot read it";
  if (e instanceof TypeError) return "the viewer did not load completely; reload the page";
  return e.message;
}

addEventListener("message", async ({ data: { file, title } }) => {
  try {
    const recording = new Uint8Array(await file.arrayBuffer());
    const call = await load(code);
    postMessage({ report: call("report", `${JSON.stringify({ title })}\n`, recording) });
  } catch (e) {
    postMessage({ problem: reason(e) });
  }
});
