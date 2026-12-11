#!/usr/bin/env bash
# Builds the browser-only copy of Ready (no server needed) into the folder given, default _site.
# GitHub Pages runs this; the page then uses static/local.js for every calculation.
set -euo pipefail
out="${1:-_site}"
rm -rf "$out" && mkdir -p "$out/static"
sed 's/^const STATIC_SITE = false;/const STATIC_SITE = true; /' static/index.html > "$out/index.html"
grep -q '^const STATIC_SITE = true;' "$out/index.html" || { echo "STATIC_SITE flag not found in static/index.html" >&2; exit 1; }
cp static/local.js static/samples.json norms.json "$out/static/"
mkdir -p "$out/pitch"  # the 55-second pitch video, with its own page
cp static/pitch.html "$out/pitch/index.html"
cp docs/ready_demo.mp4 "$out/pitch/ready_demo.mp4"
cp docs/demo_poster.jpg "$out/pitch/poster.jpg"
touch "$out/.nojekyll"
