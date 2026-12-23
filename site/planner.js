// The planner itself: calibrate's Rust code, compiled to WebAssembly.
// Used by the page and by scripts/check-site.mjs.

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** Turn the compiled module into a function from request to report. */
export async function createPlanner(source) {
  const { instance } = await WebAssembly.instantiate(await source, {});
  const { memory, alloc, dealloc, plan } = instance.exports;

  return function run(request) {
    const input = encoder.encode(JSON.stringify(request));
    const at = alloc(input.length);
    new Uint8Array(memory.buffer, at, input.length).set(input);
    const packed = plan(at, input.length);
    dealloc(at, input.length);

    // Address in the upper 32 bits, length in the lower 32.
    const address = Number(packed >> 32n) >>> 0;
    const length = Number(packed & 0xffffffffn);
    const reply = JSON.parse(decoder.decode(new Uint8Array(memory.buffer, address, length)));
    dealloc(address, length);

    if (reply.error) throw new Error(reply.error);
    return reply.report;
  };
}

/** "Qwen/Qwen2.5-7B", also when pasted as a huggingface.co link. */
export function modelId(text) {
  const id = text
    .trim()
    .replace(/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\//i, "")
    .replace(/[?#].*$/, "")
    .split("/")
    .slice(0, 2)
    .join("/");
  return /^[\w-][\w.-]*(\/[\w-][\w.-]*)?$/.test(id) ? id : null;
}

/** Same rules as `units.rs`, so the table and the recommendation agree. */
export function duration(range) {
  const one = (s) => {
    if (s < 90) return `${s.toFixed(0)}s`;
    if (s < 90 * 60) return `${(s / 60).toFixed(0)}m`;
    if (s < 48 * 3600) return `${(s / 3600).toFixed(1)}h`;
    return `${(s / 86400).toFixed(1)}d`;
  };
  const [low, high] = [one(range.low_secs), one(range.high_secs)];
  return low === high ? low : `${low}–${high}`;
}

export function usd(v) {
  if (v > 0 && v < 0.01) return "<$0.01";
  return v >= 1000 ? `$${Math.round(v).toLocaleString("en-US")}` : `$${v.toFixed(2)}`;
}

export const cost = (range) => `${usd(range.low_usd)}–${usd(range.high_usd)}`;

/**
 * Size and dimensions of a model on the Hugging Face Hub. `config` is null
 * when the repository is gated; the parameter count is public even then.
 */
export async function fetchModel(id, { signal } = {}) {
  const hub = "https://huggingface.co";
  const [info, config] = await Promise.all([
    fetch(`${hub}/api/models/${id}?expand[]=safetensors`, { signal }),
    fetch(`${hub}/${id}/resolve/main/config.json`, { signal }).catch((e) => {
      if (e.name === "AbortError") throw e;
      return null;
    }),
  ]);
  if (info.status === 401 || info.status === 404) {
    throw new Error("Hugging Face has no public model with this name.");
  }
  if (!info.ok) throw new Error(`Hugging Face answered with an error (HTTP ${info.status}).`);
  const total = (await info.json()).safetensors?.total;
  const text = config?.ok ? await config.text() : null;
  if (!total && !text) {
    throw new Error("Hugging Face does not publish the size of this model.");
  }
  return { id, hub_params: total > 0 ? total : null, config: text };
}
