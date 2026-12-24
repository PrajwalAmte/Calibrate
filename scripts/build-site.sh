#!/usr/bin/env bash
# build-site.sh — build the website (landing page, demo reports, planner, report
# viewer) into a folder that any web server can host.
#
#   ./scripts/build-site.sh [folder]          # default: target/site
#   python3 -m http.server -d target/site     # then open http://localhost:8000
#
# Needs the WebAssembly target once: rustup target add wasm32-unknown-unknown
#
# CALIBRATE_BIN   use this binary for prices and reports instead of building one
# SITE_URL        the published site; its prices are kept when no provider answers

set -euo pipefail

cd "$(dirname "$0")/.."
out="${1:-target/site}"
mkdir -p "$out/reports"
cp -R site/. "$out/"

# One module per page, each with only its own code.
module() {
  cargo build --locked -p calibrate-web --no-default-features --features "$1" --profile web --target wasm32-unknown-unknown
  cp target/wasm32-unknown-unknown/web/calibrate_web.wasm "$out/$2/calibrate.wasm"
}
module planner plan
module viewer viewer

# The viewer may run the script and style of a report, and no other inline code.
inline_hash() {
  printf 'sha256-'
  perl -0777 -ne "print \$1 if m{<$1>(.*?)</$1>}s" assets/report.html | openssl dgst -sha256 -binary | openssl base64
}
sed -e "s|REPORT_SCRIPT|$(inline_hash script)|" -e "s|REPORT_STYLE|$(inline_hash style)|" \
  site/viewer/index.html > "$out/viewer/index.html"

bin="${CALIBRATE_BIN:-}"
if [ -z "$bin" ]; then
  cargo build --locked -p calibrate
  bin=target/debug/calibrate
fi

# Demo reports, from the synthetic traces the tests use.
demo() {
  "$bin" report --offline "tests/fixtures/$1.jsonl" --output "$out/reports/$2.html" --title "Simulated run: $3"
}
demo dataloader_bound slow-data "slow data loading"
demo memory_bound memory-bound "limited by memory bandwidth"
demo multi_gpu_straggler uneven-gpus "uneven GPUs"
demo thermal_throttle overheating "overheating GPU"
demo power_limit_lowered power-limit "lowered power limit"
demo healthy_h100_gpm healthy "nothing wrong"

# The planner works without prices, so a provider outage must not block a release.
if ! "$bin" prices --output "$out/plan/prices.json"; then
  if [ -n "${SITE_URL:-}" ] && curl -fsS --retry 2 -o "$out/plan/prices.json" "${SITE_URL%/}/plan/prices.json"; then
    echo "No live prices: kept the list from $SITE_URL" >&2
  else
    echo "No prices: the planner will show memory estimates only" >&2
  fi
fi

echo "Site built in $out"
