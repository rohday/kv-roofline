#!/usr/bin/env bash
# Regression snapshot of every kvroofline output: run it before a change and after it, then compare.
#
# Usage, from the repository root (Git Bash on Windows):
#   bash scripts/regression/snapshot.sh ../snapshots/before     # before the change
#   bash scripts/regression/snapshot.sh ../snapshots/after      # after the change
#   bash scripts/regression/compare.sh ../snapshots/before ../snapshots/after
#
# The output folder is given relative to the current directory; keep it outside the repository (generated
# output is not committed). Every command runs with the output folder as working directory, so paths printed
# by the tools are the same in every snapshot. Files above 5 MiB (the sweep CSVs) are kept only as SHA-256
# checksums. About 7 minutes.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -x "$REPO/.venv/Scripts/python.exe" ]; then PY="$REPO/.venv/Scripts/python.exe"
elif [ -x "$REPO/.venv/bin/python" ]; then PY="$REPO/.venv/bin/python"
else PY="python"; fi
mkdir -p "${1:?give an output folder, e.g. ../snapshots/before}"
OUT="$(cd "$1" && pwd)"
LARGE_BYTES=$((5 * 1024 * 1024))

cd "$OUT"
export PYTHONPATH="$REPO"

run() {  # run <name> <args...>: python -m <args>, stdout and stderr to <name>.txt
  local name=$1; shift
  echo "== $name: python -m $*"
  local t0=$SECONDS
  "$PY" -m "$@" > "$name.txt" 2>&1
  echo "   done in $((SECONDS - t0)) s"
}

{
  echo "commit: $(git -C "$REPO" rev-parse HEAD)"
  echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  echo "uncommitted changes in kvroofline/ or tests/: $(git -C "$REPO" status --porcelain -- kvroofline tests | wc -l)"
  echo "python: $("$PY" --version 2>&1)"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > _meta.txt

# Sweeps (results.md, Sections 4.1 to 4.6)
run sweep_original        kvroofline.dse --grid original --out sweep_original
run sweep_extended        kvroofline.dse --out sweep_extended
run sweep_extended_2chips kvroofline.dse --chips 2 --out sweep_extended_2chips

# Energy sensitivity and attention model (Sections 4.4 and 4.5)
run sensitivity      kvroofline.dse.sensitivity --out sensitivity
run attention_report kvroofline.dse.attention_report

# Closed forms and their verification (Section 4.7)
run analysis         kvroofline.analysis
run analysis_full    kvroofline.analysis --full
run verify_analysis  kvroofline.dse.verify_analysis --check

# Regime maps under constraints (Section 4.8): the four constraint sets, every ranking, both ranges
run maps_summary          kvroofline.dse.maps --summary
run maps_hbm3             kvroofline.dse.maps --generations HBM3       --ranking all --range both --out maps_hbm3.csv
run maps_hbm3e            kvroofline.dse.maps --generations HBM3,HBM3E --ranking all --range both --out maps_hbm3e.csv
run maps_hbm4             kvroofline.dse.maps                          --ranking all --range both --out maps_hbm4.csv
run maps_hbm3e_2chips     kvroofline.dse.maps --generations HBM3,HBM3E --chips 2 --ranking all --range both --out maps_hbm3e_2chips.csv
run maps_original_default kvroofline.dse.maps --grid original --out maps_original_default.csv

echo "== tests"
"$PY" -m pytest -q -p no:cacheprovider "$REPO/tests" > tests.txt 2>&1 || true
tail -1 tests.txt

# Checksums of every file; large files are then deleted (their checksum is the record)
find . -type f ! -name '_checksums.txt' ! -name '_meta.txt' | sort | while read -r f; do sha256sum "$f"; done > _checksums.txt
find . -type f -size +"${LARGE_BYTES}"c ! -name '_checksums.txt' -print -delete | sed 's/^/removed (checksum kept): /'
find . -type d -empty -delete
echo "snapshot written to $OUT"
