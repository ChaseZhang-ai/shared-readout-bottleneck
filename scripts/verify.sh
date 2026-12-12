#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c SHA256SUMS
mkdir -p build
out=$(mktemp -d build/check.XXXXXXXX)
python3 scripts/build_paper_assets.py --datasets-dir results --out-stats "$out/stats.json" \
  --fig-dir "$out/figures" --emit-tables "$out/tables"
cmp results/paper_stats.json "$out/stats.json"
diff -qr paper/tables "$out/tables"
for f in paper/figures/*.pdf; do
  pdftoppm -scale-to 1000 -singlefile "$f" > "$out/reference.ppm"
  pdftoppm -scale-to 1000 -singlefile "$out/figures/${f##*/}" > "$out/rebuilt.ppm"
  cmp "$out/reference.ppm" "$out/rebuilt.ppm"
done
echo "Verified statistics, tables and figure renders in $out"
