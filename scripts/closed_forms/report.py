"""Write the Phase 3 closed-form tables (docs/phase3-closed-forms.md) from kvroofline/analysis/phase3.py.

Usage: python scripts/closed_forms/report.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT))

from kvroofline.analysis.phase3 import render  # noqa: E402

out = ROOT / "docs" / "phase3-closed-forms.md"
out.write_text(render(), encoding="utf-8", newline="\n")
print(f"wrote {out.relative_to(ROOT)}")
