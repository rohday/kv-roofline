"""Write the effective-bandwidth check against Ramulator 2.1 (docs/phase3-ramulator.md) from
data/ramulator/closed_loop.csv and closed_loop_default.csv.

Usage: python scripts/ramulator/report.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT))

from kvroofline.memory.ramulator_check import render  # noqa: E402

out = ROOT / "docs" / "phase3-ramulator.md"
out.write_text(render(), encoding="utf-8", newline="\n")
print(f"wrote {out.relative_to(ROOT)}")
