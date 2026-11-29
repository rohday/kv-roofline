"""Nominal against calibrated recommendation (Phase 4 plan, Section 5; Phase 5 plan, Section 7).

Run from the repository root, after `regime_config` and `worked_config` have written the nominal and the calibrated case:

    python -m kvroofline.dse.regime_config --jobs 14
    python -m kvroofline.dse.regime_config --jobs 14 --efficiency calibrated      # likewise worked_config, and low or high
    python -m kvroofline.dse.calibration_compare --case calibrated

The comparison reads the two result directories (default results/phase5 and results/phase5/<case>) and writes
`<case>/comparison.csv` in long form (section, group, metric, value), printing the same figures:

    boundary    ratio C*(case) / C*(nominal) per ranking and scope over the rows where both exist: count, 10th, 50th and 90th percentile,
                minimum and maximum, and the number of rows where C* exists in only one case; the closed-form value eta_kv / eta_w
                holds exactly for a constant byte reduction and no recurrent state
    direction   agreeing and tested cells of the direction check per family, ranking and scope, in both cases
    winners     share of the cells with a winner in both cases whose winning class differs, per ranking (and per family, scope)
    worked      share of the groups (model, chips, constraint set, ranking, scope, regime) whose worked configuration differs, per
                regime; the same for the configuration shared across models
    speed       throughput(case) / throughput(nominal) of the baseline design at reference workloads (step model)
"""

import argparse
import csv
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from kvroofline.memory.efficiency import EFFICIENCY_CASES, case_fields
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate_decode
from kvroofline.workload.model_zoo import ZOO

CELL_KEY = ("family", "model", "constraint_set", "n_chips", "ranking", "scope", "context", "batch")
GROUP_KEY = ("model", "n_chips", "constraint_set", "ranking", "scope", "regime")
SHARED_KEY = ("constraint_set", "ranking", "scope", "regime")
BOUNDARIES = (("throughput", "C_star"), ("energy", "C_star_energy"), ("edp", "C_star_edp"))
SPEED_WORKLOADS = (("Llama-3-8B", 4096, 1), ("Llama-3-8B", 32768, 16), ("Llama-3-8B", 131072, 16), ("Llama-3-8B", 32768, 256),
                   ("Llama-3-70B", 8192, 16), ("Llama-3-70B", 32768, 64), ("Qwen3-30B-A3B", 32768, 16), ("DeepSeek-V3", 32768, 16))


def read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def boundary_rows(nominal: list[dict], case: list[dict]) -> list[tuple]:
    out = []
    by = {(r["model"], r["weights"], r["batch"], r["constraint_set"]): r for r in nominal}
    for ranking, column in BOUNDARIES:
        for scope, suffix in (("unrestricted", ""), ("published range", "_in_range")):
            ratios, only_one = [], 0
            for r in case:
                a, b = by[(r["model"], r["weights"], r["batch"], r["constraint_set"])][column + suffix], r[column + suffix]
                if a and b:
                    ratios.append(float(b) / float(a))
                elif bool(a) != bool(b):
                    only_one += 1
            group = f"{ranking}, {scope}"
            out += [("boundary", group, "rows", len(ratios)), ("boundary", group, "rows with C* in one case only", only_one)]
            if ratios:
                out += [("boundary", group, name, value) for name, value in
                        (("p10", percentile(ratios, 0.1)), ("median", statistics.median(ratios)), ("p90", percentile(ratios, 0.9)),
                         ("min", min(ratios)), ("max", max(ratios)))]
    return out


def agreement(cells: list[dict]) -> dict[tuple, tuple[int, int]]:
    out: dict = defaultdict(lambda: (0, 0))
    for r in cells:
        if r["agree"] in ("True", "False"):
            a, t = out[(r["family"], r["ranking"], r["scope"])]
            out[(r["family"], r["ranking"], r["scope"])] = (a + (r["agree"] == "True"), t + 1)
    return dict(out)


def direction_rows(nominal: list[dict], case: list[dict]) -> list[tuple]:
    a, b = agreement(nominal), agreement(case)
    out = []
    for key in sorted(a):
        group = ", ".join(key)
        out += [("direction", group, "nominal agree", a[key][0]), ("direction", group, "nominal tested", a[key][1]),
                ("direction", group, "case agree", b[key][0]), ("direction", group, "case tested", b[key][1])]
    return out


def winner_rows(nominal: list[dict], case: list[dict]) -> list[tuple]:
    before = {tuple(r[k] for k in CELL_KEY): r["winner"] for r in nominal}
    counts: dict = defaultdict(lambda: [0, 0])  # group -> [cells with a winner in both, changed]
    for r in case:
        key = tuple(r[k] for k in CELL_KEY)
        if key not in before or not before[key] or not r["winner"]:
            continue
        for group in (r["ranking"], f"{r['ranking']}, {r['family']}", f"{r['ranking']}, {r['scope']}"):
            counts[group][0] += 1
            counts[group][1] += before[key] != r["winner"]
    out = []
    for group in sorted(counts):
        n, changed = counts[group]
        out += [("winners", group, "cells", n), ("winners", group, "changed", changed), ("winners", group, "share changed", changed / n)]
    return out


def worked_rows(nominal: Path, case: Path) -> list[tuple]:
    out = []
    for name, key in (("worked_config.csv", GROUP_KEY), ("worked_config_shared_models.csv", (*SHARED_KEY, "model"))):
        before = {tuple(r[k] for k in key): r["config"] for r in read(nominal / name)}
        counts: dict = defaultdict(lambda: [0, 0])
        for r in read(case / name):
            k = tuple(r[c] for c in key)
            if k not in before or not before[k] or not r["config"]:
                continue
            for group in ("all", r["regime"], f"{r['ranking']}"):
                counts[group][0] += 1
                counts[group][1] += before[k] != r["config"]
        label = "per model" if name == "worked_config.csv" else "shared across models"
        for group in sorted(counts):
            n, changed = counts[group]
            out += [("worked", f"{label}, {group}", "groups", n), ("worked", f"{label}, {group}", "changed", changed),
                    ("worked", f"{label}, {group}", "share changed", changed / n)]
    return out


def speed_rows(case_name: str) -> list[tuple]:
    hw = replace(BASELINE, **case_fields(EFFICIENCY_CASES[case_name]))
    out = []
    for model, context, batch in SPEED_WORKLOADS:
        a, b = evaluate_decode(ZOO[model], context, batch, BASELINE), evaluate_decode(ZOO[model], context, batch, hw)
        out.append(("speed", f"{model} {context // 1024}K B={batch}", "throughput ratio", b.throughput / a.throughput))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=tuple(EFFICIENCY_CASES), default="calibrated")
    parser.add_argument("--nominal", type=Path, default=Path("results/phase5"), help="directory of the nominal results")
    parser.add_argument("--results", type=Path, help="directory of the case results (default: <nominal>/<case>)")
    args = parser.parse_args(argv)
    case_dir = args.results or args.nominal / args.case
    n, c = args.nominal, case_dir
    rows = (boundary_rows(read(n / "decision_boundary.csv"), read(c / "decision_boundary.csv"))
            + direction_rows(read(n / "direction_cells.csv"), read(c / "direction_cells.csv"))
            + winner_rows(read(n / "direction_cells.csv"), read(c / "direction_cells.csv"))
            + worked_rows(n, c) + speed_rows(args.case))
    with (c / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("section", "group", "metric", "value"))
        writer.writerows((s, g, m, f"{v:.4f}" if isinstance(v, float) else v) for s, g, m, v in rows)
    for section, group, metric, value in rows:
        print(f"{section:9s} {group:45s} {metric:32s} {value:.4f}" if isinstance(value, float) else f"{section:9s} {group:45s} {metric:32s} {value}")
    print(f"\nWrote {c / 'comparison.csv'}")


if __name__ == "__main__":
    main()
