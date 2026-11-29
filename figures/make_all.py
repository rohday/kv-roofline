"""Render every Phase 5 figure from the CSVs of `python -m kvroofline.dse.figure_data`.

    python figures/make_all.py [F1 F2 F3 F4 F10 F11 ...]

Writes `figures/out/<name>.png` (200 dpi) and `.svg`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import f1_roofline  # noqa: E402
import f2_regime_map  # noqa: E402
import f3_hbm_vs_kv  # noqa: E402
import f4_onchip  # noqa: E402
import f5_model_breadth  # noqa: E402
import f6_pareto  # noqa: E402
import f10_recommendation  # noqa: E402
import f11_eta  # noqa: E402

FIGURES = {"F1": f1_roofline, "F2": f2_regime_map, "F3": f3_hbm_vs_kv, "F4": f4_onchip, "F5": f5_model_breadth, "F6": f6_pareto, "F10": f10_recommendation, "F11": f11_eta}


def main(argv: list[str]) -> None:
    unknown = [a for a in argv if a not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure {unknown}; choose from {', '.join(FIGURES)}")
    for name in argv or FIGURES:
        for path in FIGURES[name].plot():
            print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
