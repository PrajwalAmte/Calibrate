#!/usr/bin/env node
// Checks a site built by build-site.sh.
//
//   node scripts/check-site.mjs <calibrate binary> <site folder> [prices.json]
//
// Runs offline. The planner and the report viewer must give the same answers as the
// command line, the demo reports must say what the landing page says about them,
// and links within the site must lead somewhere.

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import { load } from "../site/calibrate.js";
import { cost, createPlanner, duration, modelId } from "../site/plan/planner.js";

const [binary, site, pricesFile] = process.argv.slice(2);
if (!binary || !site) {
  console.error("usage: check-site.mjs <calibrate binary> <site folder> [prices.json]");
  process.exit(2);
}

const QWEN = {
  model_type: "qwen2", hidden_act: "silu", hidden_size: 3584, intermediate_size: 18944,
  num_attention_heads: 28, num_hidden_layers: 28, num_key_value_heads: 4, vocab_size: 152064,
};
const MIXTRAL = {
  model_type: "mixtral", hidden_act: "silu", hidden_size: 4096, intermediate_size: 14336,
  num_attention_heads: 32, num_hidden_layers: 32, num_key_value_heads: 8, vocab_size: 32000,
  num_local_experts: 8, num_experts_per_tok: 2,
};
const PRICES = {
  generated_at: "2026-01-01T00:00:00Z",
  listings: [
    { provider: "RunPod", gpu_model: "RTX 4090", vram_per_gpu_gib: 24, hourly_usd: 0.69 },
    { provider: "RunPod", gpu_model: "H100 SXM", vram_per_gpu_gib: 80, hourly_usd: 2.99 },
    { provider: "Vast.ai", gpu_model: "RTX 4090", gpu_count: 4, vram_per_gpu_gib: 23.98828125,
      hourly_usd: 1.2, flags: ["PriceVolatile"] },
    { provider: "Vast.ai", gpu_model: "Mystery 9000", vram_per_gpu_gib: 96, hourly_usd: 0.1 },
    { provider: "Lambda", gpu_model: "H100 SXM5", gpu_count: 8, vram_per_gpu_gib: 80,
      hourly_usd: 23.92, availability: "Unavailable", flags: ["CurrentlyUnavailable"] },
  ],
};

// Command-line spelling of the values the page sends.
const OPTIMIZER = { none: "none", unsloth: "unsloth", deepspeed: "deep-speed" };
const QUANTIZATION = { None: "none", "8bit": "8bit", "4bit": "4bit" };

const plain = { method: "lora", optimizer_lib: "none", quantization: "None", micro_batch: 1, seq_len: 2048 };
const cases = [
  { name: "LoRA, dimensions known", config: QWEN, rows: 50_000 },
  { name: "LoRA, size only", params_b: 7.6, rows: 50_000 },
  { name: "QLoRA 70B, 3 epochs, batch 2", params_b: 70, rows: 10_000, epochs: 3, setup: { method: "qlora", micro_batch: 2 } },
  { name: "full, measured utilization", params_b: 3, rows: 20_000, utilization: 0.42, setup: { method: "full", seq_len: 1024 } },
  { name: "full, sharded over 8 GPUs", params_b: 13, rows: 5_000, setup: { method: "full", optimizer_lib: "deepspeed" } },
  { name: "Unsloth within a budget", config: QWEN, rows: 50_000, budget: 2, setup: { method: "qlora", optimizer_lib: "unsloth" } },
  { name: "8-bit LoRA", params_b: 32, rows: 1_000, setup: { quantization: "8bit" } },
  { name: "mixture of experts", config: MIXTRAL, rows: 1_000, setup: { method: "qlora" } },
  { name: "typed size over known dimensions", config: QWEN, params_b: 3.5, rows: 1_000 },
  { name: "no dataset", params_b: 1.5 },
];

const prices = pricesFile ? await readFile(pricesFile, "utf8") : JSON.stringify(PRICES);
const planner = await createPlanner(readFile(join(site, "plan/calibrate.wasm")));
const work = await mkdtemp(join(tmpdir(), "calibrate-site-"));
const run = promisify(execFile);
// Away from the developer's own configuration.
const env = { PATH: process.env.PATH, HOME: work, XDG_CONFIG_HOME: work, XDG_CACHE_HOME: work };

async function commandLine(c, i) {
  const setup = { ...plain, ...c.setup };
  const file = join(work, `prices-${i}.json`);
  await writeFile(file, prices);
  let model = "a-model";
  if (c.config) {
    model = join(work, `config-${i}.json`);
    await writeFile(model, JSON.stringify(c.config));
  }
  const args = ["plan", "--offline", "--output", "json", "--prices-file", file, "--model", model,
    "--method", setup.method, "--optimizer", OPTIMIZER[setup.optimizer_lib],
    "--quantization", QUANTIZATION[setup.quantization],
    "--batch-size", setup.micro_batch, "--seq-len", setup.seq_len, "--epochs", c.epochs ?? 1];
  if (c.params_b) args.push("--params-b", c.params_b);
  if (c.rows) args.push("--dataset-rows", c.rows);
  if (c.utilization) args.push("--mfu", c.utilization);
  if (c.budget) args.push("--budget", c.budget);
  const { stdout } = await run(binary, args.map(String), { env });
  return [model, JSON.parse(stdout)];
}

const home = await readFile(join(site, "index.html"), "utf8");

// What the landing page promises about each demo report.
const demos = {
  "slow-data": (s) => /input pipeline/i.test(s.finding.title) && Math.round(s.split.data_wait_pct / 10) === 5,
  "memory-bound": (s) => /memory-bandwidth/i.test(s.finding.title) && Math.round(s.gpu_busy_pct) === 95 && Math.round(s.mfu_pct) === 12,
  "uneven-gpus": (s) => /unevenly loaded/i.test(s.finding.title) && s.gpu_count === 4,
  overheating: (s) => /thermal/i.test(s.finding.title),
  "power-limit": (s) => /525 W of 700 W/.test(s.finding.title),
  healthy: (s) => /no significant/i.test(s.finding.title) && Math.round(s.mfu_pct) === 54,
};
assert.deepEqual([...home.matchAll(/<li><a href="reports\/([\w-]+)\.html"/g)].map((m) => m[1]), Object.keys(demos));
for (const [name, holds] of Object.entries(demos)) {
  const html = await readFile(join(site, `reports/${name}.html`), "utf8");
  const { title, summary } = JSON.parse(html.match(/<script id="data"[^>]*>(.*?)<\/script>/s)[1]);
  assert.ok(title.startsWith("Simulated run"), `${name}: ${title}`);
  assert.ok(holds(summary), `${name} no longer matches the landing page: ${summary.finding.title}`);
}

for (const page of ["index.html", "plan/index.html", "viewer/index.html"]) {
  const html = await readFile(join(site, page), "utf8");
  for (const [, link] of html.matchAll(/ (?:href|src)="(?!https:|data:)([^"]+)"/g)) {
    const [path, id] = link.split("#");
    let target = path ? join(site, dirname(page), path) : join(site, page);
    if (path.endsWith("/")) target = join(target, "index.html");
    const text = await readFile(target, "utf8");
    if (id) assert.ok(text.includes(` id="${id}"`), `${page}: nothing is called ${link}`);
  }
}
console.log("ok    demo reports and links");

// Every raw trace in the tests, and two real recordings.
const inRepository = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const fixtures = inRepository("tests/fixtures/");
const recordings = [
  ...(await readdir(fixtures)).filter((f) => f.endsWith(".jsonl")).map((f) => fixtures + f),
  inRepository("evidence/calibrate/watch_hard.jsonl"),
  inRepository("evidence/calibrate/watch_soft.jsonl"),
];
async function checkViewer() {
  const code = await readFile(join(site, "viewer/calibrate.wasm"));
  const policy = (await readFile(join(site, "viewer/index.html"), "utf8")).match(/http-equiv="Content-Security-Policy" content="([^"]+)"/)[1];
  await Promise.all(recordings.map(async (file) => {
    const page = join(work, `${basename(file)}.html`);
    await run(binary, ["report", "--offline", file, "--output", page, "--title", "A <title>"], { env });
    const call = await load(code);
    const { html, note } = call("report", '{"title":"A <title>"}\n', await readFile(file));
    assert.ok(html === await readFile(page, "utf8"), `${file}: the viewer's report differs from the command line's`);
    assert.equal(note, null, file);
    for (const tag of ["script", "style"]) {
      const inline = html.match(new RegExp(`<${tag}>(.*?)</${tag}>`, "s"))[1];
      const hash = createHash("sha256").update(inline).digest("base64");
      assert.ok(policy.includes(`${tag}-src 'self' 'sha256-${hash}'`), `the viewer's policy blocks the report's ${tag}`);
    }
  }));

  const call = await load(code);
  const recorded = await readFile(recordings.at(-1), "utf8");
  assert.match(call("report", '{"title":""}\n', recorded.slice(0, -400)).note, /^line \d+ is incomplete/);
  assert.throws(() => call("report", '{"title":""}\n', "hello"), { message: "not a calibrate recording" });
  console.log(`ok    all ${recordings.length} recordings give the command line's report in the viewer`);
}

let failed = 0;
try {
  await checkViewer();
  await Promise.all(cases.map(async (c, i) => {
    try {
      const [id, expected] = await commandLine(c, i);
      const actual = planner({
        model: { id, params_b: c.params_b, config: c.config && JSON.stringify(c.config) },
        setup: { ...plain, ...c.setup },
        dataset_rows: c.rows, epochs: c.epochs ?? 1, utilization: c.utilization, budget: c.budget,
        prices, now: expected.generated_at,
      });
      assert.deepEqual(actual, expected);
      // The page formats table cells itself; Rust formats the recommendation.
      const pick = actual.recommendation;
      if (pick?.listing.cost_range) {
        assert.ok(pick.rationale.includes(cost(pick.listing.cost_range)), pick.rationale);
        assert.ok(pick.rationale.includes(duration(pick.listing.duration_range)), pick.rationale);
      }
      console.log(`ok    ${c.name} (${actual.listings.length} listings)`);
    } catch (e) {
      failed++;
      console.log(`FAIL  ${c.name}\n${e.message}`);
    }
  }));

  assert.throws(() => planner({}), /missing field/);
  for (const [text, id] of [
    ["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B"],
    [" https://huggingface.co/Qwen/Qwen2.5-7B/tree/main?x=1 ", "Qwen/Qwen2.5-7B"],
    ["hf.co/gpt2", "gpt2"],
    ["../../etc", null],
    ["a b", null],
    ["", null],
  ]) assert.equal(modelId(text), id, text);
} finally {
  await rm(work, { recursive: true, force: true });
}
console.log(failed ? `${failed} of ${cases.length} cases differ` : `all ${cases.length} cases agree`);
process.exit(failed ? 1 : 0);
