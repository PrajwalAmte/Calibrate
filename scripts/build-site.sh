#!/usr/bin/env bash
# build-site.sh — build the web planner into a folder that any web server can host.
#
#   ./scripts/build-site.sh [folder]          # default: target/site
#   python3 -m http.server -d target/site     # then open http://localhost:8000
#
# Needs the WebAssembly target once: rustup target add wasm32-unknown-unknown
#
# CALIBRATE_BIN   use this binary to fetch prices instead of building one
# SITE_URL        the published site; its prices are kept when no provider answers

set -euo pipefail

cd "$(dirname "$0")/.."
out="${1:-target/site}"
mkdir -p "$out"

cargo build --locked -p calibrate-web --profile web --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/web/calibrate_web.wasm "$out/calibrate.wasm"
cp site/index.html site/style.css site/app.js site/planner.js "$out/"

bin="${CALIBRATE_BIN:-}"
if [ -z "$bin" ]; then
  cargo build --locked -p calibrate
  bin=target/debug/calibrate
fi

# The page works without prices, so a provider outage must not block a release.
if ! "$bin" prices --output "$out/prices.json"; then
  if [ -n "${SITE_URL:-}" ] && curl -fsS --retry 2 -o "$out/prices.json" "${SITE_URL%/}/prices.json"; then
    echo "No live prices: kept the list from $SITE_URL" >&2
  else
    echo "No prices: the page will show memory estimates only" >&2
  fi
fi

echo "Site built in $out"
