// Runs calibrate's own Rust code, compiled to WebAssembly. Used by the pages and
// by scripts/check-site.mjs. The other side is crates/web.

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** Start a module and return a function that calls one of its exports. */
export async function load(source) {
  const { instance } = await WebAssembly.instantiate(await source, {});
  const { memory, alloc, dealloc, ...exports } = instance.exports;

  return function call(name, ...parts) {
    const input = parts.map((p) => (typeof p === "string" ? encoder.encode(p) : p));
    const size = input.reduce((n, p) => n + p.length, 0);
    const at = alloc(size) >>> 0;
    let end = at;
    for (const p of input) {
      new Uint8Array(memory.buffer, end, p.length).set(p);
      end += p.length;
    }
    const packed = exports[name](at, size);
    dealloc(at, size);

    // Address in the upper 32 bits, length in the lower 32.
    const address = Number(packed >> 32n) >>> 0;
    const length = Number(packed & 0xffffffffn);
    const reply = JSON.parse(decoder.decode(new Uint8Array(memory.buffer, address, length)));
    dealloc(address, length);

    if (reply.error) throw new Error(reply.error);
    return reply.report;
  };
}
