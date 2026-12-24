// The landing page works without this file. It keeps the demo out of the Back
// button's history, ends the preview before the charts, and wires the forms.

// The planner was at this address first; links to a plan still work.
if (/^#\w+=/.test(location.hash)) location.replace(`plan/${location.hash}`);

const frame = document.getElementById("report");
const full = document.getElementById("full-report");
const runs = [...document.querySelectorAll(".runs a")];

function fit() {
  const charts = frame.contentDocument?.querySelector(".charts");
  if (charts) frame.style.height = `${charts.offsetTop + 16}px`;
}
frame.addEventListener("load", fit);
addEventListener("resize", fit);
fit();

for (const run of runs) {
  run.addEventListener("click", (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    frame.contentWindow.location.replace(run.href);
    full.href = run.href;
    for (const r of runs) r.toggleAttribute("aria-current", false);
    run.setAttribute("aria-current", "true");
    // On a phone the report is below the list, out of sight.
    if (frame.getBoundingClientRect().top > innerHeight * 0.6) frame.scrollIntoView();
  });
}

document.getElementById("planner").addEventListener("submit", (e) => {
  e.preventDefault();
  const model = new FormData(e.target).get("model").trim();
  location.href = `plan/#${new URLSearchParams({ model })}`;
});

for (const button of document.querySelectorAll("[data-copy]")) {
  const text = button.closest("li").querySelector("code").textContent;
  button.hidden = !navigator.clipboard;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    setTimeout(() => (button.textContent = "Copy"), 2000);
  });
}
