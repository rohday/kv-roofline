"""Sensitivity cases of the Phase 3 maps (Phase 3 plan, Section 7, item 5; Section 11, item 4).

Run from the repository root:

    python -m kvroofline.dse.phase3_sensitivity --jobs 14              # every case (about 40 minutes on 14 processes)
    python -m kvroofline.dse.phase3_sensitivity --cases eta-1 prefetch --jobs 14
    python -m kvroofline.dse.phase3_sensitivity --list

Every case reruns the maps of `kvroofline.dse.phase3` (reference models, three constraint sets, throughput and energy
rankings, with and without the published-range restriction) with one change against `reference`:

    reference          the maps of step 6a
    on-chip-low/high   every on-chip technology at the low / high value of each of its parameters (the table's corners)
    main-low/high      HBM3, HBM3E and HBM4 at their low / high corners
    capacity-low/high  LPDDR5X, CXL DDR5, high-bandwidth flash and NAND SSD at their low / high corners
    eta-1              no row-locality loss (eta(g) = 1 in every tier; the optimistic case of step 4)
    prefetch           prefetch step-time bound: tier 2 concurrent with tiers 0 and 1
    no-ecc             no ECC overhead (KV without ECC)
    unpaged            dense reads read a layer's whole cache (no 16-token blocks)
    output-256/16k     output length 256 / 16,384 tokens (KV lifetime, so gain-cell refresh)
    attention-a1/a2    hot-KV share from the attention model of Phase 0 (4 sinks with 30 %, 64 recent tokens with
                       30 %, power-law exponent 1 / 2), uniform models only (Llama-3-8B, Llama-3-70B)
    zipf-0.5/1         Zipf-skewed expert routing (exponent 0.5 / 1), MoE models only
    target-10/50       speed target of 10 / 50 tokens per second per request

The device lifetime does not enter the maps (it sets the writes per cell of the endurance fit,
`docs/phase3-requirements.md`), so it has no case here.

Output, in `--out` (default results/phase3_sensitivity): `cases.csv`, one row per case with the counts over all its
maps (contested cells, wins per class, winners that differ from the Phase 2 classes, gain of the best design over all
classes against the best with the Phase 2 classes, workloads a capacity tier makes fit and their speed), and
`summary_<case>.csv`, the summary rows of each case. A case already in `cases.csv` is skipped, so an interrupted run
resumes where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from dataclasses import replace
from pathlib import Path

from kvroofline.dse.maps import Selection
from kvroofline.dse.phase3 import CLASSES3, REFERENCE, Phase3Grid, run_maps, summary_row
from kvroofline.memory.technologies import BY_KEY
from kvroofline.workload.attention import AttentionShape
from kvroofline.workload.model_params import with_routing_skew
from kvroofline.workload.model_zoo import ZOO

TIERS = {"on-chip": ("on-chip",), "main": ("main",), "capacity": ("capacity",)}
UNIFORM_MODELS = tuple(n for n in REFERENCE if ZOO[n].moe is None and n.startswith("Llama"))
MOE_MODELS = tuple(n for n in REFERENCE if ZOO[n].moe is not None)
SELECTIONS = tuple(Selection(r, p) for r in ("throughput", "energy") for p in (False, True))


def _corners(tier: str, corner: str) -> tuple[tuple[str, str], ...]:
    return tuple((k, corner) for k, t in BY_KEY.items() if t.tier == tier)


def case_settings(case: str) -> dict:
    """models, grid, selections and model transform of one case."""
    g = Phase3Grid()
    out = {"models": REFERENCE, "grid": g, "selections": SELECTIONS, "transform": None}
    for tier in TIERS:
        for corner in ("low", "high"):
            if case == f"{tier}-{corner}":
                return {**out, "grid": replace(g, corners=_corners(tier, corner))}
    simple = {
        "reference": g,
        "eta-1": replace(g, row_locality=False),
        "prefetch": replace(g, bound="prefetch"),
        "no-ecc": replace(g, ecc=False),
        "unpaged": replace(g, page_tokens=None),
        "output-256": replace(g, output_tokens=256),
        "output-16k": replace(g, output_tokens=16384),
    }
    if case in simple:
        return {**out, "grid": simple[case]}
    if case.startswith("attention-a"):
        alpha = float(case.removeprefix("attention-a"))
        return {**out, "models": UNIFORM_MODELS, "grid": replace(g, attention=AttentionShape(4, 0.3, 64, 0.3, alpha))}
    if case.startswith("zipf-"):
        s = float(case.removeprefix("zipf-"))
        return {**out, "models": MOE_MODELS, "transform": lambda m, s=s: with_routing_skew(m, s)}
    if case.startswith("target-"):
        t = float(case.removeprefix("target-"))
        return {**out, "selections": tuple(Selection(x.ranking, x.published_range, t) for x in SELECTIONS)}
    raise ValueError(f"unknown case {case!r}")


CASES = ("reference", "on-chip-low", "on-chip-high", "main-low", "main-high", "capacity-low", "capacity-high", "eta-1",
         "prefetch", "no-ecc", "unpaged", "output-256", "output-16k", "attention-a1", "attention-a2", "zipf-0.5", "zipf-1",
         "target-10", "target-50")


def aggregate(case: str, results) -> tuple[dict, list[dict]]:
    """The case row of cases.csv and the summary rows of its maps."""
    rows, contested, fits = [], [], []
    for name, mm in results.items():
        for (set_name, n, label), by_sel in mm.maps.items():
            if label != "all":
                continue
            p2 = mm.maps[(set_name, n, "phase2")]
            for s, m in by_sel.items():
                rows.append({"case": case, **summary_row(name, set_name, m, p2[s])})
                for k, c in m.cells.items():
                    p = p2[s].cells[k]
                    if c.design is not None and not c.needed_to_fit:
                        flip = s.ranking != "throughput"
                        gain = None
                        if c.combined is not None and p.combined is not None:
                            a, b = c.ratio(c.combined), p.ratio(p.combined)
                            gain = b / a if flip else a / b
                        contested.append((s.ranking, c.winner, p.winner, gain))
                    # cells that need a design to fit, whose best design over all classes has a capacity tier
                    if c.combined is not None and c.needed_to_fit and "capacity" in c.combined["interventions"] and s.ranking == "throughput":
                        fits.append((1e3 / c.combined["t_summed_ms"], p.reason == "does not fit"))
    row = {"case": case}
    for rank in ("throughput", "energy"):
        sub = [x for x in contested if x[0] == rank]
        gains = [x[3] for x in sub if x[3] is not None]
        row[f"{rank}_contested"] = len(sub)
        for k in CLASSES3:
            row[f"{rank}_won_{k}"] = sum(1 for x in sub if x[1] == k)
        row[f"{rank}_winner_changed"] = sum(1 for x in sub if x[1] != x[2])
        row[f"{rank}_median_gain"] = statistics.median(gains) if gains else None
        row[f"{rank}_max_gain"] = max(gains) if gains else None
    speeds = [f[0] for f in fits]
    row["t2_fit_cells"] = len(fits)
    row["t2_newly_fit"] = sum(1 for f in fits if f[1])
    row["t2_median_tok_s"] = statistics.median(speeds) if speeds else None
    row["t2_max_tok_s"] = max(speeds) if speeds else None
    row["t2_at_10_tok_s"] = sum(1 for x in speeds if x >= 10)
    return row, rows


def run_cases(cases: tuple[str, ...], out_dir: Path, jobs: int = 1, log=print) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cases.csv"
    done = list(csv.DictReader(path.open())) if path.exists() else []
    finished = {r["case"] for r in done}
    for case in cases:
        if case in finished:
            log(f"{case}: already in {path}, skipped")
            continue
        start = time.perf_counter()
        st = case_settings(case)
        results = run_maps(st["models"], st["selections"], st["grid"], jobs=jobs, log=lambda *_: None, transform=st["transform"])
        row, rows = aggregate(case, results)
        with (out_dir / f"summary_{case}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        new = not path.exists()
        with path.open("a", newline="") as f:  # written after every case, so an interrupted run keeps what it did
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        done.append(row)
        log(f"{case}: {time.perf_counter() - start:.0f} s | " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                                                        for k, v in row.items() if k != "case"))
    return done


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES, metavar="CASE", help="cases (default: all)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default: 1)")
    parser.add_argument("--out", type=Path, default=Path("results/phase3_sensitivity"), help="output directory")
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(CASES))
        return
    run_cases(tuple(args.cases), args.out, args.jobs)


if __name__ == "__main__":
    main()
