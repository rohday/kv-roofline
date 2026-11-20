"""Write the Phase 3 requirement tables and the endurance and retention fit (docs/phase3-requirements.md).

Usage: python scripts/requirements/report.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT))

from kvroofline.memory.requirements_report import render  # noqa: E402

out = ROOT / "docs" / "phase3-requirements.md"
out.write_text(render(), encoding="utf-8", newline="\n")
print(f"wrote {out.relative_to(ROOT)}")
