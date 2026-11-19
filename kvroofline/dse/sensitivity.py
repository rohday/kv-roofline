"""Sensitivity of the design selection to the uncertain cost parameters (baseline spec, Section 7).

Each parameter in `SENSITIVITY_RANGES` is set to its low and then its high
value, with all other parameters at nominal. For every selection (workload,
SRAM-bandwidth scenario, area budget and objective), the result is compared
with the nominal result. A conclusion is reported as robust only if it does
not change across these variants.

Run from the repository root:

    python -m kvroofline.dse.sensitivity          # writes results/sensitivity.csv
"""

import argparse
import csv
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

from kvroofline.cost.params import NOMINAL, SENSITIVITY_RANGES, CostParams
from kvroofline.dse.grid import AREA_BUDGETS_MM2, DEFAULT_GRID, SweepGrid
from kvroofline.dse.select import OBJECTIVES, winning_class
from kvroofline.dse.sweep import sweep_workload

DESIGN_KEYS = ("kv_format", "sparsity_budget", "sram_mib", "hbm_bw_tbs")


def selections(
    params: CostParams, grid: SweepGrid = DEFAULT_GRID, budgets: tuple[float, ...] = AREA_BUDGETS_MM2
) -> dict[tuple, dict]:
    """Winning class, chosen design and dominant energy term for every selection under `params`.

    A selection is made per workload, SRAM bandwidth, peak compute, objective and area budget.
    """
    out = {}
    for model in grid.models:
        for context in grid.contexts:
            for batch in grid.batches:
                rows = sweep_workload(model, context, batch, grid, params)
                for sram_bw, peak in product(grid.sram_bandwidths, grid.peak_flops):
                    scenario = [r for r in rows if r["sram_bw_tbs"] == sram_bw / 1e12 and r["peak_tflops"] == peak / 1e12]
                    for objective in OBJECTIVES:
                        for budget in budgets:
                            winner, best = winning_class(scenario, budget, objective)
                            if best["any"] is None:
                                continue
                            key = (model.name, context, batch, sram_bw, objective, budget, peak)
                            out[key] = {
                                "winner": winner,
                                "design": tuple(best["any"][k] for k in DESIGN_KEYS),
                                "energy_dominant": best["any"]["energy_dominant"],
                            }
    return out


def compare(nominal: dict[tuple, dict], variant: dict[tuple, dict]) -> dict[str, dict[str, int]]:
    """Per objective: number of selections and how many changed winner, design or dominant energy term."""
    counts = {o: {"selections": 0, "winner": 0, "design": 0, "energy_dominant": 0} for o in OBJECTIVES}
    for key, nom in nominal.items():
        c = counts[key[4]]
        c["selections"] += 1
        var = variant[key]
        for field in ("winner", "design", "energy_dominant"):
            c[field] += var[field] != nom[field]
    return counts


def run(out_dir: Path, grid: SweepGrid = DEFAULT_GRID, budgets: tuple[float, ...] = AREA_BUDGETS_MM2) -> list[dict]:
    """Compare every low and high variant with nominal; write sensitivity.csv and return its rows."""
    nominal = selections(NOMINAL, grid, budgets)
    rows = []
    for name, values in SENSITIVITY_RANGES.items():
        for side, value in zip(("low", "high"), values):
            counts = compare(nominal, selections(replace(NOMINAL, **{name: value}), grid, budgets))
            for objective, c in counts.items():
                rows.append(
                    {
                        "parameter": name,
                        "side": side,
                        "value": value,
                        "objective": objective,
                        "selections": c["selections"],
                        "winner_changed": c["winner"],
                        "design_changed": c["design"],
                        "energy_dominant_changed": c["energy_dominant"],
                    }
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sensitivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory (default: results)")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    rows = run(args.out)
    for r in rows:
        print(
            f"{r['parameter']:26} {r['side']:4} {r['objective']:10} "
            f"winner {r['winner_changed']:4}/{r['selections']}  design {r['design_changed']:4}  "
            f"dominant {r['energy_dominant_changed']:4}"
        )
    print(f"Wrote {args.out}/sensitivity.csv in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
