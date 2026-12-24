// The page: reads the form, fetches the model and prices, shows the plan.

import { cost, createPlanner, duration, fetchModel, modelId, usd } from "./planner.js";

const $ = (id) => document.getElementById(id);
const form = $("form");

const DEFAULTS = {
  model: "Qwen/Qwen2.5-7B", method: "lora", rows: "10000", tokens: "2048", epochs: "1",
  utilization: "30", params: "", library: "none", weights: "None", batch: "1", budget: "",
};
const NUMBERS = ["rows", "tokens", "epochs", "params", "batch", "budget"];
const EXTRAS = ["params", "library", "weights", "batch", "budget"];
const SUGGESTED = [
  "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-32B", "meta-llama/Llama-3.1-8B",
  "meta-llama/Llama-3.1-70B", "mistralai/Mistral-7B-v0.3", "google/gemma-2-9b", "microsoft/phi-4",
];
const METHODS = {
  lora: "Trains small adapters on a 16-bit model.",
  qlora: "Trains adapters on a 4-bit model. Needs the least memory.",
  full: "Trains every weight. Needs the most memory.",
};
const PARTS = [
  ["Weights", "weights_gib"], ["Gradients", "gradients_gib"], ["Optimizer", "optimizer_gib"],
  ["Activations", "activations_gib"], ["Logits and loss", "logits_gib"], ["Runtime", "overhead_gib"],
];
const FLAGS = {
  Spot: "can be interrupted", CommunityCloud: "community host", PriceVolatile: "price can change",
  LowReliability: "less reliable host", CurrentlyUnavailable: "sold out when checked",
  UnknownGpu: "speed not known",
};
const MARKETS = [
  ["PriceVolatile", "This is a marketplace offer, so the price can change."],
  ["CommunityCloud", "This GPU belongs to a community host, not the provider."],
];
const FIRST_ROWS = 8;
const OLD_PRICES_HOURS = 48;

let planner;
let prices = null; // { text, at } or null when the price list could not be loaded
let model = null; // what the Hub said about the model in the form
let modelProblem = "";
let showAll = false;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const gib = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
const count = (n) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e11 ? 0 : n >= 1e10 ? 1 : 2)}B` : `${(n / 1e6).toFixed(0)}M`;
// RunPod adds "(community)"; the page says that in words.
const gpuName = (l) =>
  (l.gpu_count > 1 ? `${l.gpu_count}× ` : "") + l.gpu_model.replace(/ \(community\)$/, "");
const price = (l) => (l.cost_range ? cost(l.cost_range) : `${usd(l.hourly_usd)} per hour`);
const sentence = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// The form and the address -----------------------------------------------------

// By name: FormData would leave out the weights whenever that field is disabled.
const read = () => Object.fromEntries(Object.keys(DEFAULTS).map((k) => [k, form.elements[k].value]));

function fill(values) {
  for (const [name, value] of Object.entries({ ...DEFAULTS, ...values })) {
    const field = form.elements[name];
    if (field) field.value = value;
  }
  // An unknown choice in a link leaves nothing selected; fall back.
  for (const name of ["method", "library", "weights"]) {
    if (!form.elements[name].value) form.elements[name].value = DEFAULTS[name];
  }
  if (EXTRAS.some((k) => form.elements[k].value !== DEFAULTS[k])) $("more").open = true;
}

// Kept after the "#", so it can be shared but is never sent to a server.
function fromAddress() {
  const known = [...new URLSearchParams(location.hash.slice(1))].filter(([k]) => k in DEFAULTS);
  return Object.fromEntries(known);
}
function toAddress(values) {
  const changed = Object.entries(DEFAULTS)
    .filter(([k, v]) => values[k] !== undefined && values[k] !== v)
    .map(([k]) => `${k}=${encodeURIComponent(values[k]).replaceAll("%2F", "/")}`);
  history.replaceState(null, "", changed.length ? `#${changed.join("&")}` : location.pathname);
}

function setHelp(name, text, bad = false) {
  const help = $(`${name}-help`);
  help.textContent = text;
  help.classList.toggle("bad", bad);
  form.elements[name].setAttribute?.("aria-invalid", String(bad));
}

function rangeProblem(input) {
  const v = input.validity;
  if (v.valid) return "";
  if (v.badInput) return "Enter a number.";
  if (v.valueMissing) return "Enter a number.";
  if (v.stepMismatch) return "Use a whole number.";
  if (v.rangeUnderflow) return `Must be at least ${input.min}.`;
  return `Must be at most ${Number(input.max).toLocaleString("en-US")}.`;
}

function numbersAreValid() {
  let ok = true;
  for (const name of NUMBERS) {
    const problem = rangeProblem(form.elements[name]);
    if (problem) ok = false;
    setHelp(name, problem || ($(`${name}-help`).dataset.help ?? ""), Boolean(problem));
  }
  return ok;
}

// Data -------------------------------------------------------------------------

async function loadPrices() {
  const r = await fetch("prices.json", { cache: "no-cache" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const text = await r.text();
  return { text, at: new Date(JSON.parse(text).generated_at) };
}

const models = new Map();
let lookup = new AbortController();

async function loadModel() {
  const text = form.elements.model.value;
  lookup.abort();
  lookup = new AbortController();
  const { signal } = lookup;
  model = null;
  modelProblem = "";
  if (!text.trim()) return update();

  const id = modelId(text);
  if (!id) {
    modelProblem = "Use the form organisation/model.";
    return update();
  }
  if (!models.has(id)) {
    setHelp("model", "Looking it up on Hugging Face…");
    $("results").setAttribute("aria-busy", "true");
    try {
      models.set(id, await fetchModel(id, { signal }));
    } catch (e) {
      if (signal.aborted) return;
      modelProblem = e instanceof TypeError ? "Hugging Face could not be reached." : e.message;
      return update();
    }
    if (signal.aborted) return;
  }
  model = models.get(id);
  update();
}

let suggesting = new AbortController();
let suggestTimer;
function suggest(text) {
  clearTimeout(suggestTimer);
  suggesting.abort();
  if (text.trim().length < 3) return showSuggestions(SUGGESTED);
  suggestTimer = setTimeout(async () => {
    suggesting = new AbortController();
    const query = new URLSearchParams({ search: text.trim(), filter: "safetensors", sort: "downloads", limit: "8" });
    try {
      const r = await fetch(`https://huggingface.co/api/models?${query}`, { signal: suggesting.signal });
      if (r.ok) showSuggestions((await r.json()).map((m) => m.id));
    } catch {
      // Suggestions are a convenience; the lookup itself reports problems.
    }
  }, 250);
}
function showSuggestions(ids) {
  $("models").replaceChildren(...ids.map((value) => el("option", { value })));
}

// The plan ---------------------------------------------------------------------

function request(v) {
  const optional = (x) => (x === "" ? null : Number(x));
  return {
    model: {
      id: model?.id ?? "my-model",
      params_b: optional(v.params),
      hub_params: model?.hub_params ?? null,
      config: model?.config ?? null,
    },
    setup: {
      method: v.method,
      optimizer_lib: v.library,
      quantization: v.method === "lora" ? v.weights : "None",
      micro_batch: Number(v.batch),
      seq_len: Number(v.tokens),
    },
    dataset_rows: optional(v.rows),
    epochs: Number(v.epochs),
    utilization: Number(v.utilization) / 100,
    budget: optional(v.budget),
    prices: prices?.text ?? "[]",
    now: new Date().toISOString(),
  };
}

function notice(text, bad = false) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
  $("notice").classList.toggle("bad", bad);
}

function update() {
  if (!planner) return;
  const v = read();
  $("utilization-value").textContent = `${v.utilization}%`;
  $("method-help").textContent = METHODS[v.method];
  form.elements.weights.disabled = v.method !== "lora";
  $("weights-help").textContent =
    v.method === "lora" ? "" : v.method === "qlora" ? "QLoRA always uses 4-bit." : "Full training needs 16-bit.";
  toAddress(v);
  $("results").setAttribute("aria-busy", "false");
  $("skeleton").hidden = true;

  const typed = v.params !== "";
  const numbersOk = numbersAreValid();
  setHelp("model", modelProblem, Boolean(modelProblem) && !typed);
  if (!numbersOk) {
    $("plan").classList.add("stale");
    return notice("Fix the marked field to update the plan.", true);
  }
  if (!model && !typed) {
    // Nothing on screen would be about this model.
    $("plan").hidden = true;
    if (modelProblem) $("more").open = true;
    return notice(modelProblem
      ? "No plan yet. Check the model name, or enter its parameters under More options."
      : "Enter a model to see its plan.");
  }

  let report;
  try {
    report = planner(request(v));
  } catch (e) {
    $("plan").classList.add("stale");
    return notice(sentence(e.message), true);
  }
  notice("");
  $("plan").classList.remove("stale");
  $("plan").hidden = false;
  describeModel(report.workload.model, typed);
  showAnswer(report, v);
  showMemory(report);
  showOffers(report);
  $("command").textContent = command(v);
}

function describeModel(m, typed) {
  const size = `${count(m.param_count_b * 1e9)} parameters`;
  const moe = m.active_param_count_b < m.param_count_b - 0.01
    ? `, ${count(m.active_param_count_b * 1e9)} active per token` : "";
  const how = !m.architecture_estimated ? `, ${m.num_layers} layers.`
    : typed ? ". Layer sizes are estimated from this."
    : ". Access is restricted, so layer sizes are estimated.";
  setHelp("model", size + moe + how);
}

function showAnswer(report, v) {
  const pick = report.recommendation;
  const figure = $("answer-figure");
  const [title, detail, alternative] = [$("answer-title"), $("answer-detail"), $("answer-alternative")];
  alternative.textContent = "";
  figure.hidden = !pick;
  if (pick) {
    const l = pick.listing;
    title.textContent = `Cheapest fit: ${gpuName(l)} on ${l.provider}`;
    figure.textContent = price(l);
    detail.textContent = l.duration_range
      ? `${duration(l.duration_range)} of training at ${usd(l.hourly_usd)} per hour.`
      : v.rows ? "No time estimate: the speed of this GPU is not known." : "Add the number of training examples to see time and cost.";
    const caution = MARKETS.find(([flag]) => l.flags.includes(flag))?.[1];
    if (caution) {
      // Sorted by cost, so the first one is the cheapest.
      const steady = report.listings.find(
        (x) => !x.flags.length && !x.over_budget && (x.cost_range || !l.cost_range));
      alternative.textContent = caution + (steady
        ? ` Cheapest from a cloud’s own machines: ${gpuName(steady)} on ${steady.provider}, ${price(steady)}.` : "");
    }
    return;
  }
  const overBudget = report.skipped_providers.find((s) => s.name === "budget");
  if (!prices) {
    title.textContent = "Prices are not available right now";
    detail.textContent = "The memory estimate below does not need them. Try again later for time and cost.";
  } else if (overBudget) {
    title.textContent = "Nothing fits this budget";
    detail.textContent = `${sentence(overBudget.reason)}.`;
  } else if (report.listings.length) {
    title.textContent = `Every GPU that fits${v.budget ? " this budget" : ""} was sold out`;
    detail.textContent = "This is from when the prices were checked. Stock changes often, so try again later.";
  } else {
    title.textContent = "No listed GPU has enough memory";
    detail.textContent = [
      v.method === "qlora" ? "Shorter examples or a smaller batch need less memory." : "QLoRA needs far less memory.",
      v.library === "deepspeed" ? "" : "DeepSpeed ZeRO-3, under More options, splits the model over several GPUs.",
    ].join(" ");
  }
}

function showMemory({ workload: w, recommendation: pick }) {
  const total = w.vram.total_gib;
  const card = w.fitting_tiers.length ? parseInt(w.fitting_tiers[0], 10) : null;
  const split = pick && pick.listing.required_vram_per_gpu_gib < total - 0.05
    ? ` Split over ${pick.listing.gpu_count} GPUs, each needs ${gib(pick.listing.required_vram_per_gpu_gib)} GiB.` : "";
  $("memory-summary").textContent = (card
    ? `${gib(total)} GiB. It fits ${card === 8 || card === 80 ? "an" : "a"} ${card} GB card.`
    : `${gib(total)} GiB, more than any single GPU has.`) + split;

  const bar = $("memory-bar");
  bar.replaceChildren();
  const rows = PARTS.map(([name, key], i) => {
    const value = w.vram[key];
    if (value > 0) {
      const text = `${name}: ${value.toFixed(2)} GiB`;
      const part = el("span", { class: `k${i + 1}`, tabindex: "0", role: "img", "aria-label": text });
      part.style.flex = `${value} 1 0`;
      part.addEventListener("pointermove", (e) => showTip(text, e.clientX, e.clientY));
      part.addEventListener("focus", () => {
        const box = part.getBoundingClientRect();
        showTip(text, box.left, box.bottom);
      });
      for (const end of ["pointerleave", "blur"]) part.addEventListener(end, hideTip);
      bar.append(part);
    }
    return el("tr", {},
      el("th", { scope: "row" }, el("span", { class: `key k${i + 1}` }), name),
      el("td", {}, value.toFixed(2)));
  });
  if (card && card > total) {
    const free = card - total;
    const rest = el("span", { class: "free" }, free / card > 0.14 ? `${gib(free)} free` : "");
    rest.style.flex = `${free} 1 0`;
    bar.append(rest);
  }
  $("memory-parts").replaceChildren(...rows);
  $("memory-notes").textContent = `${w.vram.notes.map(sentence).join(". ")}.`;
}

function showOffers(report) {
  const { listings, excluded_too_small: small } = report;
  const table = $("offers-table");
  table.hidden = !listings.length;
  const parts = [];
  if (prices) {
    const hours = (Date.now() - prices.at) / 36e5;
    const when = prices.at.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
    parts.push(`Prices from ${when}${hours > OLD_PRICES_HOURS ? ", so check them before you rent" : ""}.`);
    if (small) parts.push(`${small} ${small === 1 ? "offer has" : "offers have"} too little memory.`);
  } else {
    parts.push("The price list could not be loaded.");
  }
  $("offers-summary").textContent = parts.join(" ");

  const visible = showAll ? listings : listings.slice(0, FIRST_ROWS);
  $("offers").replaceChildren(...visible.map((l) => {
    const notes = l.flags.map((f) => FLAGS[f]).filter(Boolean);
    if (l.over_budget) notes.push("over budget");
    return el("tr", {},
      el("th", { scope: "row" }, gpuName(l), notes.length ? el("small", {}, sentence(notes.join(", "))) : null),
      el("td", { class: "provider" }, l.provider),
      el("td", { class: "n memory" }, `${Math.round(l.vram_per_gpu_gib)} GB`),
      el("td", { class: "n hourly" }, usd(l.hourly_usd), el("span", { class: "sr" }, " per hour")),
      el("td", { class: "n time" }, l.duration_range ? duration(l.duration_range) : "not known"),
      el("td", { class: "n cost" }, l.cost_range ? cost(l.cost_range) : "not known"));
  }));
  const button = $("offers-all");
  button.hidden = listings.length <= FIRST_ROWS;
  button.textContent = showAll ? "Show fewer" : `Show all ${listings.length}`;
}

function command(v) {
  const parts = ["calibrate plan", `--model ${model?.id ?? "my-model"}`];
  const add = (flag, value, normal) => {
    if (value !== "" && value !== normal) parts.push(`${flag} ${value}`);
  };
  add("--params-b", v.params);
  add("--method", v.method, "lora");
  add("--dataset-rows", v.rows);
  add("--seq-len", v.tokens, "2048");
  add("--epochs", v.epochs, "1");
  add("--batch-size", v.batch, "1");
  add("--optimizer", v.library === "deepspeed" ? "deep-speed" : v.library, "none");
  if (v.method === "lora") add("--quantization", v.weights === "None" ? "none" : v.weights, "none");
  add("--mfu", String(Number(v.utilization) / 100), "0.3");
  add("--budget", v.budget);
  return parts.join(" ");
}

function showTip(text, x, y) {
  const tip = $("tip");
  tip.textContent = text;
  tip.hidden = false;
  const left = Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 8));
  tip.style.transform = `translate(${left}px, ${y + 14}px)`;
}
const hideTip = () => ($("tip").hidden = true);

// Wiring -----------------------------------------------------------------------

form.addEventListener("submit", (e) => e.preventDefault());
form.addEventListener("input", (e) => {
  if (e.target.name !== "model") return update();
  const text = e.target.value;
  const chosen = [...$("models").options].some((o) => o.value === text);
  if (chosen) loadModel();
  else suggest(text);
});
form.elements.model.addEventListener("change", loadModel);
$("offers-all").addEventListener("click", () => {
  showAll = !showAll;
  update();
});
$("copy").addEventListener("click", async () => {
  const button = $("copy");
  try {
    await navigator.clipboard.writeText($("command").textContent);
    button.textContent = "Copied";
  } catch {
    getSelection().selectAllChildren($("command"));
    button.textContent = "Selected, now press copy";
  }
  setTimeout(() => (button.textContent = "Copy command"), 2000);
});
addEventListener("hashchange", () => {
  fill(fromAddress());
  loadModel();
});

fill(fromAddress());
showSuggestions(SUGGESTED);
$("utilization-value").textContent = `${form.elements.utilization.value}%`;
try {
  [planner, prices] = await Promise.all([
    createPlanner(fetch("calibrate.wasm").then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.arrayBuffer();
    })),
    loadPrices().catch(() => null),
  ]);
  await loadModel();
} catch (e) {
  console.error(e);
  $("skeleton").hidden = true;
  $("results").setAttribute("aria-busy", "false");
  notice("The planner could not start. Reload the page, or use calibrate plan on the command line.", true);
}
