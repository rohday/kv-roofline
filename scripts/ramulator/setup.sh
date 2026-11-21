#!/usr/bin/env bash
# Build Ramulator 2.1 with the closed-loop frontend of the Phase 3 effective-bandwidth check.
#
# Usage (Linux shell): bash scripts/ramulator/setup.sh [ramulator directory, default ~/ramulator2-main]
# Clones github.com/CMU-SAFARI/ramulator2 at the commit used for the results if the directory does not exist, copies
# closed_loop.cpp into its frontend sources, adds it to the build, regenerates the Python wrappers and builds the
# Python module (needs g++ >= 12, cmake >= 3.20, Python >= 3.10 with pyyaml).
set -euo pipefail

COMMIT=7bead6c  # Ramulator 2.1 commit used for the results in results.md
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:-$HOME/ramulator2-main}"

if [ ! -d "$DIR" ]; then
  git clone https://github.com/CMU-SAFARI/ramulator2.git "$DIR"
  git -C "$DIR" checkout "$COMMIT"
fi
echo "ramulator at $(git -C "$DIR" rev-parse --short HEAD) (results use $COMMIT)"

mkdir -p "$DIR/src/ramulator/frontend/impl/closed_loop"
cp "$HERE/closed_loop.cpp" "$DIR/src/ramulator/frontend/impl/closed_loop/closed_loop.cpp"
CMAKE="$DIR/src/ramulator/frontend/CMakeLists.txt"
if ! grep -q "impl/closed_loop/closed_loop.cpp" "$CMAKE"; then
  sed -i 's|  impl/memory_trace/pum_trace.cpp|  impl/memory_trace/pum_trace.cpp\n  impl/closed_loop/closed_loop.cpp|' "$CMAKE"
fi

cd "$DIR"
PYTHONPATH="$DIR/python" python3 -m ramulator codegen > /dev/null  # Python wrapper of the new frontend
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build --parallel "$(nproc)" 2>&1 | tail -2
test -f "$DIR/python/ramulator/frontend/closed_loop.py" || { echo "wrapper ramulator.frontend.ClosedLoop missing"; exit 1; }
echo "built $DIR (Python package in $DIR/python)"
