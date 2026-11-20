"""Write the Phase 3 technology reference (docs/phase3-technologies.md) and Section 3 of docs/references.md
from kvroofline/memory/technologies.py.

Usage: python scripts/technologies/report.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT))

from kvroofline.memory.technology_report import render, splice_references  # noqa: E402

out = ROOT / "docs" / "phase3-technologies.md"
out.write_text(render(), encoding="utf-8", newline="\n")
print(f"wrote {out.relative_to(ROOT)}")

refs = ROOT / "docs" / "references.md"
refs.write_text(splice_references(refs.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
print(f"updated {refs.relative_to(ROOT)} (Section 3)")
