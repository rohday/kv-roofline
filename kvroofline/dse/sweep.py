"""Evaluate every design in the grid and write the results.

Run from the repository root:

    python -m kvroofline.dse                   # extended grid (HBM to 12 TB/s), one chip, writes results/
    python -m kvroofline.dse --chips 2         # the same designs on exactly 2 chips
    python -m kvroofline.dse --grid original   # grid of the first sweep (HBM to 6 TB/s)
    python -m kvroofline.dse --help

Sweep columns: SRAM bandwidth, HBM bandwidth, HBM stacks and peak compute are per chip, as are
SRAM size and added area. Throughput, step time and power are for the design on all `n_chips` chips.
Every design of a sweep is evaluated on exactly the grid's `n_chips` chips (a fixed system size, not a
maximum); a design whose weights and KV cache do not fit in the HBM of those chips has `feasible` False.
Sweeps with different chip counts are never combined, so a selection never ranks designs of different
chip counts.
"""

import argparse
import csv
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

from kvroofline.evidence.compression_range import published_range_label_for_model
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.memory.efficiency import case_fields
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.workload.kv_formats import BF16
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.cost.area import added_area
from kvroofline.cost.energy import step_energy
from kvroofline.cost.hbm import BASELINE_HBM, HBMConfig
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.dse.grid import AREA_BUDGETS_MM2, CHIP_COUNTS, DEFAULT_GRID, EXTENDED_GRID, SweepGrid
from kvroofline.dse.select import CLASSES, OBJECTIVES, best_under_budget, winning_class

MiB = 2**20


def _interventions(
    kv_format_name: str,
    sparsity_budget: int | None,
    sram_mib: float,
    hbm_bw: float,
    hbm: HBMConfig,
    explicit_configs: bool,
    baseline: HardwareConfig,
) -> tuple[str, bool]:
    """Intervention classes used by a design, and whether any knob is below the baseline.

    On a grid of target bandwidths, higher HBM bandwidth is a bandwidth above the baseline's, and a lower bandwidth
    is only a downgrade. On a grid of explicit configurations, every configuration other than the baseline's five
    HBM3 stacks is an HBM intervention (a lower bandwidth is both an intervention and a downgrade), so that a design
    on fewer stacks, or of another generation at lower bandwidth, is not classified by its bandwidth alone.
    """
    used = []
    if kv_format_name != BF16.name or sparsity_budget is not None:
        used.append("kv")
    if sram_mib * MiB > baseline.sram_capacity:
        used.append("sram")
    higher_hbm = hbm != BASELINE_HBM if explicit_configs else hbm_bw > baseline.hbm_bandwidth
    if higher_hbm:
        used.append("hbm")
    downgrade = sram_mib * MiB < baseline.sram_capacity or hbm_bw < baseline.hbm_bandwidth
    return "+".join(used) or "none", downgrade


def sweep_workload(
    model: ModelConfig,
    context: int,
    batch: int,
    grid: SweepGrid = DEFAULT_GRID,
    params: CostParams = NOMINAL,
    baseline: HardwareConfig = BASELINE,
) -> list[dict]:
    """All designs for one (model, context, batch) workload, one row per design."""
    rows = []
    for kv_format in grid.kv_formats:
        for budget in grid.sparsity_budgets:
            sparsity = None if budget is None else QuestSparsity(token_budget=budget)
            step = decode_step(model, context, batch, kv_format, sparsity, grid.bytes_per_weight, grid.speculative)
            published_range = published_range_label_for_model(
                kv_format, sparsity, context, model.name, transfer=grid.evidence_transfer
            )
            n_chips = grid.n_chips
            for sram_bw in grid.sram_bandwidths:
                for sram_mib in grid.sram_mib:
                    for (hbm_bw, hbm), peak_flops in product(grid.hbm_options(), grid.peak_flops):
                        hw = replace(
                            baseline,
                            name="sweep",
                            peak_flops=peak_flops,
                            sram_capacity=sram_mib * MiB,
                            sram_bandwidth=sram_bw,
                            hbm_bandwidth=hbm_bw,
                            n_chips=n_chips,
                            **case_fields(grid.efficiency),
                        )
                        r = evaluate(step, hw)
                        e = step_energy(r, hw, params, hbm)
                        a = added_area(hw, kv_format, params, baseline, hbm)
                        interventions, downgrade = _interventions(
                            kv_format.name, budget, sram_mib, hbm_bw, hbm, grid.hbm_configs is not None, baseline
                        )
                        rows.append(
                            {
                                "model": model.name,
                                "context": context,
                                "batch": batch,
                                "sram_bw_tbs": sram_bw / 1e12,
                                "kv_format": kv_format.name,
                                "sparsity_budget": budget or 0,
                                "kv_bits_effective": kv_format.effective_bits,
                                "kv_read_fraction": step.kv_read_fraction,
                                "published_range": published_range,
                                "sram_mib": sram_mib,
                                "hbm_bw_tbs": hbm_bw / 1e12,
                                "hbm_generation": hbm.generation.name,
                                "hbm_stacks": hbm.stacks,
                                "interventions": interventions,
                                "downgrade": downgrade,
                                "feasible": r.feasible and a.fits_reticle,
                                "alpha": r.sram_resident_fraction,
                                "limiter": r.limiter,
                                "ai_hbm": r.arithmetic_intensity,
                                "t_summed_ms": r.t_summed * 1e3,
                                "t_overlapped_ms": r.t_overlapped * 1e3,
                                "throughput": r.throughput,
                                "energy_per_token_mj": e.per_token * 1e3,
                                **{f"e_{k}_mj": v * 1e3 for k, v in e.terms_per_token().items()},
                                "energy_dominant": e.dominant_term,
                                "power_w": e.power,
                                "added_area_mm2": a.added_mm2,
                                "peak_tflops": peak_flops / 1e12,
                                "n_chips": n_chips,
                                "area_charged_mm2": a.charged_mm2,
                            }
                        )
    return rows


def _write(path: Path, rows: list[dict], header: list[str], writer_cache: dict) -> None:
    if path not in writer_cache:
        f = path.open("w", newline="")
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        writer_cache[path] = (f, w)
    writer_cache[path][1].writerows(rows)


def run(
    out_dir: Path,
    grid: SweepGrid = DEFAULT_GRID,
    params: CostParams = NOMINAL,
    budgets: tuple[float, ...] = AREA_BUDGETS_MM2,
) -> dict[str, int]:
    """Run the sweep; write sweep.csv (every design) and best_by_budget.csv (one row per selection).

    Each workload, SRAM-bandwidth and peak-compute scenario and budget is selected once per objective in
    `OBJECTIVES`, among the designs that fit on the grid's chip count.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict = {}
    counts = {"designs": 0, "selections": 0}
    try:
        for model in grid.models:
            for context in grid.contexts:
                for batch in grid.batches:
                    rows = sweep_workload(model, context, batch, grid, params)
                    _write(out_dir / "sweep.csv", rows, list(rows[0]), writers)
                    counts["designs"] += len(rows)
                    best_rows = []
                    for sram_bw, peak in product(grid.sram_bandwidths, grid.peak_flops):
                        scenario = [r for r in rows if r["sram_bw_tbs"] == sram_bw / 1e12 and r["peak_tflops"] == peak / 1e12]
                        for objective in OBJECTIVES:
                            for budget in budgets:
                                winner, best = winning_class(scenario, budget, objective)
                                for label in (*CLASSES, "any"):
                                    choice = best[label]
                                    if choice is None:
                                        continue
                                    best_rows.append(
                                        {
                                            "objective": objective,
                                            "budget_mm2": budget,
                                            "allowed": label,
                                            "single_class_winner": winner,
                                            **choice,
                                        }
                                    )
                    # Workloads whose KV cache never fits in HBM have no feasible design to select.
                    if best_rows:
                        _write(out_dir / "best_by_budget.csv", best_rows, list(best_rows[0]), writers)
                        counts["selections"] += len(best_rows)
    finally:
        for f, _ in writers.values():
            f.close()
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory (default: results)")
    parser.add_argument(
        "--grid", choices=("extended", "original"), default="extended", help="grid to sweep (default: extended)"
    )
    parser.add_argument(
        "--chips", type=int, choices=CHIP_COUNTS, default=1, help="evaluate every design on this many chips (default: 1)"
    )
    args = parser.parse_args(argv)
    grid = replace(EXTENDED_GRID if args.grid == "extended" else DEFAULT_GRID, n_chips=args.chips)
    print(f"Sweeping {grid.size:,} design points ...")
    start = time.perf_counter()
    counts = run(args.out, grid)
    print(
        f"Wrote {counts['designs']:,} designs and {counts['selections']:,} selections "
        f"to {args.out}/ in {time.perf_counter() - start:.1f} s"
    )
