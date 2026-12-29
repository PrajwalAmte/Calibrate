#!/usr/bin/env bash
# Body of the GitHub Action (action.yml). Inputs arrive as CALIBRATE_* variables
# so that none of them is ever pasted into shell source.
set -euo pipefail

out="${CALIBRATE_OUT:?}"
mkdir -p "$out"
repo="PrajwalAmte/Calibrate"

install_release() {
  local version="${CALIBRATE_VERSION:-}"
  if [ -z "$version" ]; then
    version="v$(sed -n 's/^version = "\(.*\)"/\1/p' "$(dirname "$0")/../Cargo.toml" | head -1)"
  fi
  local target
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
    Linux-aarch64) target=aarch64-unknown-linux-gnu ;;
    Darwin-arm64) target=aarch64-apple-darwin ;;
    Darwin-x86_64) target=x86_64-apple-darwin ;;
    *) echo "::error::calibrate has no release for $(uname -s) $(uname -m)"; exit 1 ;;
  esac
  local name="calibrate-$version-$target" dir
  dir="$(mktemp -d)"
  local url="${CALIBRATE_RELEASE_BASE:-https://github.com/$repo/releases/download}/$version"
  curl -fsSL --retry 3 -o "$dir/$name.tar.gz" "$url/$name.tar.gz"
  curl -fsSL --retry 3 -o "$dir/SHA256SUMS" "$url/SHA256SUMS"
  (
    cd "$dir"
    grep " $name.tar.gz\$" SHA256SUMS > expected
    if command -v sha256sum >/dev/null; then sha256sum -c expected; else shasum -a 256 -c expected; fi
    tar xzf "$name.tar.gz"
  )
  CALIBRATE_BIN="$dir/$name/calibrate"
}

if [ -n "${CALIBRATE_COMMAND:-}" ] && [ -n "${CALIBRATE_LOAD:-}" ]; then
  echo "::error::give either 'command' or 'load', not both"
  exit 1
fi

[ -n "${CALIBRATE_BIN:-}" ] || install_release

cost=()
[ -z "${CALIBRATE_COST:-}" ] || cost=(--cost-per-hour "$CALIBRATE_COST")

if [ -n "${CALIBRATE_LOAD:-}" ]; then
  current="$out/current.json"
  # Split into words, but do not expand any "*" in them.
  set -f
  # shellcheck disable=SC2206
  options=($CALIBRATE_LOAD)
  set +f
  "$CALIBRATE_BIN" load "${options[@]}" ${cost[@]+"${cost[@]}"} --save "$current"
else
  current="$out/current.jsonl"
  # A failed job fails the step with its own exit code.
  "$CALIBRATE_BIN" run ${cost[@]+"${cost[@]}"} --record "$current" -- \
    bash -euo pipefail -c "${CALIBRATE_COMMAND:?set the command or the load input}"
fi
"$CALIBRATE_BIN" report "$current" --title "calibrate performance check" \
  -o "$out/report.html" >/dev/null

summary="${GITHUB_STEP_SUMMARY:-/dev/stdout}"
baseline="${CALIBRATE_BASELINE:-}"
if [ -z "$baseline" ] || [ ! -f "$baseline" ]; then
  {
    echo "### calibrate: no baseline yet"
    echo
    echo "Download \`${current##*/}\` from this run's artifact and commit it as the baseline."
  } >>"$summary"
  exit 0
fi

status=0
"$CALIBRATE_BIN" compare "$baseline" "$current" --output markdown \
  --fail-on-regression "${CALIBRATE_MAX_REGRESSION:-10}" >"$out/comparison.md" || status=$?
cat "$out/comparison.md" >>"$summary"
exit "$status"
