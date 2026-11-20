"""Regime maps of every Phase 2 model and the cross-model summary (Phase 2 plan, Section 7).

Run from the repository root:

    python -m kvroofline.dse.phase2                                  # every model, throughput, both ranges
    python -m kvroofline.dse.phase2 --models Llama-3.2-1B DeepSeek-V3 --ranking all
    python -m kvroofline.dse.phase2 --bytes-per-weight 1             # FP8 weights (sensitivity case)
    python -m kvroofline.dse.phase2 --speculative 3 0.8              # speculative decoding (sensitivity case)

For each model the regime maps of `kvroofline.dse.maps` are computed on `PHASE2_GRID` (the extended grid with the
FP8 KV format added) under the three constraint sets of Phase 1, named by the HBM generations they allow (HBM3
only, up to HBM3E, up to HBM4; area budget 100 mm², six stacks), on one chip and on the smallest chip count that
holds the model's weights (plan Section 7, item 4). Each map holds one chip count. Accuracy labels use the
model's evidence family (`kvroofline.evidence.compression_range.model_family`); models without one have no design
inside the published range except the uncompressed ones.

Output, in `--out` (default results/phase2): `maps.csv` with every cell of every map (the columns of
`kvroofline.dse.maps.write_csv`, plus the constraint set), and `summary.csv` with one row per model, constraint
set, chip count and selection (plan Section 7, item 5). The summary is also printed.
"""

import argparse
import csv
import statistics
from dataclasses import replace
from pathlib import Path

from kvroofline.dse.grid import CHIP_COUNTS, EXTENDED_GRID, SweepGrid
from kvroofline.dse.maps import Constraints, RegimeMap, Selection, regime_maps
from kvroofline.dse.select import RANKINGS
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.kv_formats import BF16, FP8, INT2_KIVI, INT4, INT8
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.speculative import SpeculativeDecoding

PHASE2_GRID = replace(EXTENDED_GRID, kv_formats=(BF16, FP8, INT8, INT4, INT2_KIVI))

CONSTRAINT_SETS = {
    "HBM3 only": ("HBM3",),
    "up to HBM3E": ("HBM3", "HBM3E"),
    "up to HBM4": ("HBM3", "HBM3E", "HBM4"),
}


def weight_chip_count(model: ModelConfig, bytes_per_weight: float = 2.0) -> int | None:
    """Smallest chip count of `CHIP_COUNTS` whose HBM holds the model's weights (all experts), or None."""
    return next((n for n in CHIP_COUNTS if model.weight_bytes(bytes_per_weight) <= n * BASELINE.hbm_capacity), None)


def chip_counts(model: ModelConfig, bytes_per_weight: float = 2.0) -> tuple[int, ...]:
    """One chip, and the smallest chip count that holds the weights if that is more (plan Section 7, item 4)."""
    smallest = weight_chip_count(model, bytes_per_weight)
    return tuple(sorted({1, smallest})) if smallest else (1,)


def model_maps(
    model: ModelConfig,
    selections: tuple[Selection, ...],
    grid: SweepGrid = PHASE2_GRID,
    sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS,
) -> dict[tuple[str, int], dict[Selection, RegimeMap]]:
    """Regime maps of one model: (constraint set, chip count) -> selection -> map."""
    grid = replace(grid, models=(model,))
    out = {}
    for name, generations in sets.items():
        for n in chip_counts(model, grid.bytes_per_weight):
            out[(name, n)] = regime_maps(selections, Constraints(hbm_generations=generations, n_chips=n), grid)
    return out


def summary_row(model: str, set_name: str, m: RegimeMap) -> dict:
    """Counts and median gains of one map (plan Section 7, item 5)."""
    cells = list(m.cells.values())
    designed = [c for c in cells if c.design is not None]
    contested = [c for c in designed if not c.needed_to_fit]
    count = lambda cond: sum(1 for c in cells if cond(c))  # noqa: E731
    median = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    return {
        "model": model,
        "constraint_set": set_name,
        "n_chips": m.constraints.n_chips,
        "ranking": m.selection.ranking,
        "published_range_only": m.selection.published_range,
        "workloads": len(cells),
        "does_not_fit": count(lambda c: c.reason == "does not fit"),
        "none_within_range": count(lambda c: c.reason == "none within range"),
        "forced_to_compress": sum(1 for c in designed if c.needed_to_fit),
        "won_hbm": sum(1 for c in contested if c.winner == "hbm"),
        "won_kv": sum(1 for c in contested if c.winner == "kv"),
        "won_sram": sum(1 for c in contested if c.winner == "sram"),
        "won_combined_or_baseline": sum(1 for c in contested if c.winner in ("combined", "baseline")),
        "median_winner_ratio": median([c.ratio(c.design) for c in contested]),
        "median_combined_ratio": median([c.ratio(c.combined) for c in contested]),
    }


def run(
    models: tuple[str, ...] = PHASE2_MODELS,
    selections: tuple[Selection, ...] = (Selection(), Selection(published_range=True)),
    grid: SweepGrid = PHASE2_GRID,
    out_dir: Path | None = None,
    log=print,
    transform=None,
) -> list[dict]:
    """Maps and summary rows of `models`; writes maps.csv and summary.csv to `out_dir` if given.
    `transform` (model -> model) changes each model before its maps are computed (routing skew)."""
    summary, map_rows = [], []
    for name in models:
        model = ZOO[name] if transform is None else transform(ZOO[name])
        for (set_name, n), maps in model_maps(model, selections, grid).items():
            for m in maps.values():
                row = summary_row(name, set_name, m)
                summary.append(row)
                map_rows += [{"constraint_set": set_name, **r} for r in m.rows()]
                log(_format(row))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for path, rows in ((out_dir / "summary.csv", summary), (out_dir / "maps.csv", map_rows)):
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return summary


def _format(r: dict) -> str:
    ratio = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    scope = "range" if r["published_range_only"] else "any"
    return (f"{r['model']:20s} {r['constraint_set']:12s} {r['n_chips']} chip {r['ranking']:10s} {scope:5s} | "
            f"HBM {r['won_hbm']:2d} KV {r['won_kv']:2d} SRAM {r['won_sram']:2d} other {r['won_combined_or_baseline']:2d} | "
            f"forced {r['forced_to_compress']:2d} no-fit {r['does_not_fit']:2d} none-in-range {r['none_within_range']:2d} | "
            f"median {ratio(r['median_winner_ratio'])} combined {ratio(r['median_combined_ratio'])}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(PHASE2_MODELS), choices=PHASE2_MODELS, metavar="MODEL", help="models (default: all Phase 2 models)")
    parser.add_argument("--ranking", choices=(*RANKINGS, "all"), default="throughput", help="ranking (default: throughput)")
    parser.add_argument("--bytes-per-weight", type=float, default=2.0, help="2 for BF16 weights (default), 1 for FP8")
    parser.add_argument("--speculative", nargs=2, type=float, metavar=("N_DRAFT", "ACCEPTANCE"), help="speculative decoding (default: none)")
    parser.add_argument(
        "--direct-evidence", action="store_true",
        help="count only accuracy evidence measured on each model itself, not evidence of its family (sensitivity case)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/phase2"), help="output directory (default: results/phase2)")
    args = parser.parse_args(argv)
    spec = None if args.speculative is None else SpeculativeDecoding(int(args.speculative[0]), args.speculative[1])
    grid = replace(PHASE2_GRID, bytes_per_weight=args.bytes_per_weight, speculative=spec, evidence_transfer=not args.direct_evidence)
    rankings = RANKINGS if args.ranking == "all" else (args.ranking,)
    selections = tuple(Selection(r, p) for r in rankings for p in (False, True))
    rows = run(tuple(args.models), selections, grid, args.out)
    print(f"\nWrote {len(rows)} summary rows to {args.out / 'summary.csv'} and the cells to {args.out / 'maps.csv'}")


if __name__ == "__main__":
    main()
