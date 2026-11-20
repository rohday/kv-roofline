#!/usr/bin/env bash
# Compare two snapshots made by snapshot.sh: every checksum, then a diff of the text outputs that differ.
# Lines that report run times are ignored. A change meant to leave results unchanged differs only in tests.txt
# (when tests were added).
#
# Usage, from anywhere: bash scripts/regression/compare.sh <before> <after>
set -uo pipefail
A="$(cd "${1:?first snapshot}" && pwd)"; B="$(cd "${2:?second snapshot}" && pwd)"
TIMING='( in [0-9.]+ ?s\b|[0-9.]+ s\)?$|passed in |^   done in )'

# checksum lines are "<hash> <space or *><path>" (sha256sum marks binary mode with *)
declare -A SA SB
load() { local -n map=$1; while read -r sum file; do map["${file#\*}"]=$sum; done < "$2/_checksums.txt"; }
load SA "$A"; load SB "$B"

same=0; differ=0
for file in $(printf '%s\n' "${!SA[@]}" | sort); do
  if [ -z "${SB[$file]:-}" ]; then echo "MISSING in $2: $file"; differ=$((differ+1)); continue; fi
  if [ "${SA[$file]}" = "${SB[$file]}" ]; then same=$((same+1)); continue; fi
  if [ -f "$A/$file" ] && [ -f "$B/$file" ] && diff -q <(grep -Ev "$TIMING" "$A/$file") <(grep -Ev "$TIMING" "$B/$file") >/dev/null; then
    same=$((same+1))   # differs only in run times
  else
    echo "DIFFERS: $file"; differ=$((differ+1))
    [ -f "$A/$file" ] && [ -f "$B/$file" ] && diff <(grep -Ev "$TIMING" "$A/$file") <(grep -Ev "$TIMING" "$B/$file") | head -20
  fi
done
for file in "${!SB[@]}"; do [ -z "${SA[$file]:-}" ] && { echo "NEW in $2: $file"; differ=$((differ+1)); }; done
echo "identical: $same   different, missing or new: $differ"
[ "$differ" -eq 0 ]
