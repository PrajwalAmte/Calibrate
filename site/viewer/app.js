// The page: takes a recording, shows its report in a frame and offers it as a file.

const $ = (id) => document.getElementById(id);

let worker = null; // busy with a file

function say(text, bad = false) {
  $("status").hidden = !text;
  $("status").classList.toggle("bad", bad);
  // Messages mark code with backticks.
  $("status").replaceChildren(...text.split("`").map((part, i) => {
    if (i % 2 === 0) return part;
    const code = document.createElement("code");
    code.textContent = part;
    return code;
  }));
}

function open(file) {
  worker?.terminate();
  worker = new Worker("worker.js", { type: "module" });
  // Like the command line: run.jsonl becomes run.html, "calibrate report — run".
  const stem = file.name.replace(/(?<=.)\.[^.]*$/, "");

  say(`Reading ${file.name}…`);
  worker.addEventListener("message", ({ data: { report, problem } }) => {
    worker.terminate();
    if (report) return show(report, file.name, stem);
    const isPage = /\.html?$/i.test(file.name);
    const why = isPage ? "if it is a finished report, open it directly in your browser" : problem;
    say(`${file.name} did not open: ${why}.`, true);
  });
  worker.addEventListener("error", () => {
    say("The viewer did not load completely. Reload the page.", true);
  });
  worker.postMessage({ file, title: `calibrate report — ${stem}` });
}

function show({ html, note }, name, stem) {
  // A new frame each time, so that reports do not pile up behind the Back button.
  const frame = document.createElement("iframe");
  frame.title = `Report of ${name}`;
  frame.srcdoc = html;
  frame.addEventListener("load", () => {
    const { body } = frame.contentDocument;
    // Blank when the site changed after this page was opened: the page's policy
    // allows only the report script of its own version.
    const drawn = body.querySelector("h1") !== null;
    $("toolbar").hidden = !drawn;
    $("start").hidden = drawn;
    if (!drawn) {
      frame.remove();
      say("The viewer has been updated. Reload this page and open the file again.", true);
      return;
    }

    const fit = () => (frame.style.height = `${body.offsetHeight}px`);
    new frame.contentWindow.ResizeObserver(fit).observe(body);
    fit();
    takeDrops(frame.contentWindow);

    const save = $("save");
    if (save.href) URL.revokeObjectURL(save.href);
    save.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    save.download = `${stem}.html`;
    $("name").textContent = name;
    document.title = `${name} | calibrate`;
    say(note ? `${name}: ${note}.` : "");
    scrollTo(0, 0);
    $("name").focus({ preventScroll: true });
  });
  $("report").replaceChildren(frame);
}

// Drag events inside the report's frame do not reach the page, so both listen.
let leaving;
function takeDrops(target) {
  target.addEventListener("dragover", (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    document.body.classList.add("dropping");
    clearTimeout(leaving);
    leaving = setTimeout(() => document.body.classList.remove("dropping"), 200);
  });
  target.addEventListener("drop", (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    if (e.dataTransfer.files.length) open(e.dataTransfer.files[0]);
  });
}
takeDrops(window);

for (const button of document.querySelectorAll("[data-choose]")) {
  button.addEventListener("click", () => $("file").click());
}
$("file").addEventListener("change", (e) => {
  const [file] = e.target.files;
  e.target.value = ""; // so that the same file can be opened again
  if (file) open(file);
});
