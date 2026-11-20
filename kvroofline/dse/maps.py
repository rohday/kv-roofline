"""Regime maps under constraints: the winning design and its binding limit for every workload.

Run from the repository root:

    python -m kvroofline.dse.maps                                  # default constraints, ranked by throughput
    python -m kvroofline.dse.maps --chips 2 --generations HBM3E,HBM4 --ranking all --range both
    python -m kvroofline.dse.maps --speed-target 30 --out results/maps_target.csv
    python -m kvroofline.dse.maps --summary                        # the counts quoted in results.md, Section 4.8
    python -m kvroofline.dse.maps --help

The cells of every printed map are written to `results/maps.csv` (or `--out`): one row per cell, with the winning
design (KV format, sparse-read budget, SRAM size, HBM bandwidth, generation and stacks), its metrics, its binding
limit and the best design over all intervention classes together (`combined_` columns).

Constraints (`Constraints`, all optional): on-chip area budget (added area per chip), maximum HBM stacks per chip,
allowed HBM generations, chip count, power cap per chip, peak compute per chip. On the extended grid, every
configuration (generation and stack count) of the allowed generations within the stack limit is available; on the
original grid, a bandwidth is realized with the oldest allowed generation that reaches it within the stack limit
(`kvroofline.cost.hbm`) and is not available if no allowed generation reaches it. Every design is evaluated on exactly
the chosen chip count (ideal scaling, no communication: multi-chip speeds are upper bounds), so a map holds one chip
count and no winner or speedup is computed across chip counts. Energy per FLOP stays the H100 value at any peak
compute. Power is the average power of a step, energy per step over step time, divided by the chip count. The area
budget counts the added area without credit for less SRAM or fewer HBM stacks than the baseline (`area_charged_mm2`).

Selection (`Selection`): a ranking (throughput, energy per token or energy-delay product), an optional restriction
to the published accuracy range (score kept 0.98) and an optional speed target (minimum decode tokens per second
per request, 1 / step time). Ties are broken as in `kvroofline.dse.select.rank_key`.

A cell shows the winning intervention class (the single class, among KV compression, larger SRAM and higher HBM
bandwidth, whose best design ranks highest; "combo" if only a combination of classes meets the constraints,
"base" if the baseline itself wins), the ranked metric of the winning design relative to the baseline design on the
same chip count (speedup for the throughput ranking, energy per token or energy-delay product for the others, where
lower is better), the binding limit of the winning design and, when it ranks higher, the best design over all classes
together. The binding limit is accuracy evidence or a constraint if lifting it gives a better design, otherwise
capacity if the workload does not fit without KV compression, otherwise the resource that sets the step time (HBM
bandwidth, SRAM, compute) or, for the energy and energy-delay rankings, the largest energy term (weights, KV, compute,
static).

Designs with less HBM bandwidth than the baseline (below 3.35 TB/s) compete only when a power cap is set or the
allowed generations and the stack limit exclude the baseline's HBM (five HBM3 stacks); otherwise they are excluded. A
cell won by such a design is marked "below base". A design that is below the baseline only in SRAM (32 MiB against the
baseline's 37.5 MiB) never competes: it changes a design by under 0.1% and would make a map depend on whether the
baseline's HBM is allowed. On the extended grid every HBM
configuration other than the baseline's five HBM3 stacks counts as higher HBM bandwidth, including one with less
bandwidth, so a compressed design on fewer stacks is a combination of classes. Empty cells say why: does not fit, no
design allowed (and which constraint to lift), none within range, or target not reachable (with the binding limit of
the fastest design over all classes together, and whether lifting a constraint that binds it reaches the target).
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from kvroofline.cost.hbm import BASELINE_STACKS, HBM_GENERATIONS, MAX_STACKS
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.dse.grid import CHIP_COUNTS, DEFAULT_GRID, EXTENDED_GRID, SweepGrid, check_chip_count
from kvroofline.dse.select import RANKINGS, edp, rank_key, winning_class
from kvroofline.dse.sweep import sweep_workload
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import fits_in_hbm
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.workload.kv_formats import BF16

MiB = 2**20
MAP_SRAM_BANDWIDTH = BASELINE.sram_bandwidth  # the SRAM bandwidth of the regime maps (results.md, Section 4.1)
MAP_AREA_BUDGET_MM2 = 100.0
GENERATION_NAMES = tuple(g.name for g in HBM_GENERATIONS)
GAIN_TOLERANCE = 1e-9  # relative improvement below which lifting a limit is not counted as an improvement

CLASS_LABELS = {"kv": "KV", "sram": "SRAM", "hbm": "HBM", "combined": "combo", "baseline": "base"}
LIMITER_NAMES = {"hbm": "HBM bandwidth", "sram": "SRAM", "compute": "compute"}
ENERGY_TERM_NAMES = {"weights": "energy: weights", "kv": "energy: KV", "compute": "energy: compute", "static": "energy: static"}
LIMIT_ABBREVIATIONS = {
    "HBM bandwidth": "BW",
    "SRAM": "SRAM",
    "compute": "comp",
    "capacity": "cap",
    "accuracy evidence": "acc",
    "area budget": "area",
    "HBM stacks": "stacks",
    "HBM generations": "gen",
    "power cap": "power",
    "energy: weights": "E:wts",
    "energy: KV": "E:KV",
    "energy: compute": "E:comp",
    "energy: static": "E:stat",
}
RATIO_UNITS = {"throughput": "", "energy": " E", "edp": " EDP"}  # in a label: the ranked metric relative to the baseline


@dataclass(frozen=True)
class Constraints:
    """Limits on the designs that may be selected. The defaults reproduce the earlier regime map."""

    area_budget_mm2: float = MAP_AREA_BUDGET_MM2  # added area per chip, without credit for less SRAM or fewer HBM stacks
    max_stacks: int = MAX_STACKS  # HBM stacks per chip
    hbm_generations: tuple[str, ...] = GENERATION_NAMES
    n_chips: int = 1
    power_cap_w: float | None = None  # average power per chip
    peak_flops: float = BASELINE.peak_flops  # per chip

    def __post_init__(self):
        if not self.area_budget_mm2 >= 0:
            raise ValueError(f"area_budget_mm2 must not be negative; got {self.area_budget_mm2!r}")
        if not 1 <= self.max_stacks <= MAX_STACKS:
            raise ValueError(f"max_stacks must be in 1..{MAX_STACKS}; got {self.max_stacks!r}")
        if not self.hbm_generations or not set(self.hbm_generations) <= set(GENERATION_NAMES):
            raise ValueError(f"hbm_generations must be a non-empty subset of {GENERATION_NAMES}; got {self.hbm_generations!r}")
        check_chip_count(self.n_chips)
        if self.power_cap_w is not None and not self.power_cap_w > 0:
            raise ValueError(f"power_cap_w must be positive; got {self.power_cap_w!r}")
        if not self.peak_flops > 0:
            raise ValueError(f"peak_flops must be positive; got {self.peak_flops!r}")

    @property
    def admits_below_baseline(self) -> bool:
        """Designs with less HBM bandwidth than the baseline compete under a power cap, or if the baseline's HBM (five HBM3 stacks) is not allowed."""
        return self.power_cap_w is not None or "HBM3" not in self.hbm_generations or self.max_stacks < BASELINE_STACKS


@dataclass(frozen=True)
class Selection:
    """How the winner is chosen: ranking, restriction to the published accuracy range, optional speed target."""

    ranking: str = "throughput"
    published_range: bool = False
    speed_target: float | None = None  # minimum decode tokens per second per request

    def __post_init__(self):
        if self.ranking not in RANKINGS:
            raise ValueError(f"ranking must be one of {RANKINGS}; got {self.ranking!r}")
        if self.speed_target is not None and not self.speed_target > 0:
            raise ValueError(f"speed_target must be positive; got {self.speed_target!r}")


def ranked_ratio(design: dict, baseline: dict, ranking: str) -> float:
    """The ranked metric of `design` relative to `baseline`: speedup, or energy per token or EDP ratio (lower is better)."""
    if ranking == "throughput":
        return design["throughput"] / baseline["throughput"]
    if ranking == "energy":
        return design["energy_per_token_mj"] / baseline["energy_per_token_mj"]
    return edp(design) / edp(baseline)


@dataclass(frozen=True)
class Cell:
    """Outcome for one workload. `design` is a sweep row; it is None for an empty cell, whose `reason` says why."""

    model: str
    context: int
    batch: int
    ranking: str
    winner: str | None  # "kv", "sram", "hbm", "combined", "baseline"; None for an empty cell
    design: dict | None
    combined: dict | None  # best design over all classes together (may equal `design`)
    baseline: dict  # the baseline design on the same chip count
    needed_to_fit: bool  # the baseline does not fit, so ratios to it are undefined
    binding: str | None  # binding limit of `design`
    reason: str | None  # empty cells: "does not fit", "no design allowed: ...", "none within range", "target not reachable: ..."
    lifting_reaches_target: bool | None = None  # "target not reachable" cells whose limit is a constraint: does lifting it reach the target

    @property
    def below_baseline(self) -> bool:
        """The design has less HBM bandwidth than the baseline (such designs compete only under the conditions of `Constraints.admits_below_baseline`)."""
        return self.design is not None and self.design["downgrade"]

    def ratio(self, design: dict | None, ranking: str | None = None) -> float | None:
        """Ratio of `design` to the baseline in the ranked metric (or `ranking`); None if undefined."""
        if design is None or self.needed_to_fit:
            return None
        return ranked_ratio(design, self.baseline, ranking or self.ranking)

    @property
    def speedup(self) -> float | None:
        return self.ratio(self.design, "throughput")

    @property
    def combined_gain(self) -> bool:
        """The best combined design ranks higher than the winning design."""
        if self.design is None or self.combined is self.design:
            return False
        winner, best = rank_key(self.design, self.ranking)[0], rank_key(self.combined, self.ranking)[0]
        return (best - winner) / abs(winner) > GAIN_TOLERANCE

    def label(self) -> str:
        if self.design is None:
            kind, _, detail = self.reason.partition(": ")
            short = {"target not reachable": "target", "no design allowed": "no design", "none within range": "none in range"}.get(kind, kind)
            text = f"{short}: {LIMIT_ABBREVIATIONS.get(detail, detail)}" if detail else short
            return text + {True: ", lifting reaches it", False: ", lifting does not"}.get(self.lifting_reaches_target, "")
        text = CLASS_LABELS[self.winner] + (" fit" if self.needed_to_fit else f" {_format_ratio(self.ratio(self.design))}{RATIO_UNITS[self.ranking]}")
        if not (self.needed_to_fit and self.binding == "capacity"):
            text += f" [{LIMIT_ABBREVIATIONS[self.binding]}]"
        if self.below_baseline:
            text += " (below base)"
        if self.combined_gain and not self.needed_to_fit:
            text += f" (combined {_format_ratio(self.ratio(self.combined))})"
        return text


def _format_ratio(value: float) -> str:
    return f"{value:.2f}×" if value < 1.1 else f"{value:.1f}×"


@dataclass(frozen=True)
class RegimeMap:
    constraints: Constraints
    selection: Selection
    models: tuple[str, ...]
    contexts: tuple[int, ...]
    batches: tuple[int, ...]
    cells: dict  # (model, context, batch) -> Cell
    bandwidths_tbs: tuple[float, ...]  # HBM bandwidths of the grid that the constraints allow

    def cell(self, model: str, context: int, batch: int) -> Cell:
        return self.cells[(model, context, batch)]

    def summary(self) -> Counter:
        """Number of cells by label of the winning class, or by the reason of an empty cell."""
        return Counter(CLASS_LABELS[c.winner] if c.design else c.reason.split(":")[0] for c in self.cells.values())

    def table(self, model: str | None = None) -> str:
        """Markdown table of the labels, contexts as rows and batch sizes as columns.

        One model, or (default) every model side by side, with columns tagged by the model's size (8B, 70B).
        """
        models = (model,) if model else self.models
        tag = (lambda m: f"{m.split('-')[-1]} ") if len(models) > 1 else (lambda m: "")
        columns = [(m, b) for m in models for b in self.batches]
        lines = ["| Context | " + " | ".join(f"{tag(m)}B={b}" for m, b in columns) + " |", "|---|" + "---|" * len(columns)]
        for context in self.contexts:
            cells = " | ".join(self.cell(m, context, b).label() for m, b in columns)
            lines.append(f"| {context // 1024}K | {cells} |")
        return "\n".join(lines)

    def rows(self) -> list[dict]:
        """One dict per cell, for CSV: the cell, the winning design and the best combined design."""
        c, s = self.constraints, self.selection
        out = []
        for cell in self.cells.values():
            row = {
                "model": cell.model,
                "context": cell.context,
                "batch": cell.batch,
                "n_chips": c.n_chips,
                "ranking": s.ranking,
                "published_range_only": s.published_range,
                "speed_target_tok_s": s.speed_target,
                "area_budget_mm2": c.area_budget_mm2,
                "max_stacks": c.max_stacks,
                "hbm_generations": "+".join(c.hbm_generations),
                "power_cap_w_per_chip": c.power_cap_w,
                "peak_tflops": c.peak_flops / 1e12,
                "status": "design" if cell.design else "empty",
                "reason": cell.reason,
                "lifting_reaches_target": cell.lifting_reaches_target,
                "winner_class": cell.winner,
                "binding_limit": cell.binding,
                "needed_to_fit": cell.needed_to_fit,
                "below_baseline": cell.below_baseline,
            }
            for prefix, d in (("", cell.design), ("combined_", cell.combined)):
                row.update(
                    {
                        f"{prefix}speedup": cell.ratio(d, "throughput"),
                        f"{prefix}energy_per_token_ratio": cell.ratio(d, "energy"),
                        f"{prefix}edp_ratio": cell.ratio(d, "edp"),
                        **_design_columns(d, prefix),
                    }
                )
            out.append(row)
        return out


def _design_columns(d: dict | None, prefix: str) -> dict:
    keys = (
        ("interventions", "interventions"),
        ("kv_format", "kv_format"),
        ("sparsity_budget", "sparsity_budget"),
        ("sram_mib", "sram_mib"),
        ("hbm_bw_tbs", "hbm_bw_tbs"),
        ("hbm_generation", "hbm_generation"),
        ("hbm_stacks", "hbm_stacks"),
        ("published_range", "published_range"),
        ("throughput", "throughput_tok_s"),
        ("tokens_per_s_per_request", None),
        ("energy_per_token_mj", "energy_per_token_mj"),
        ("power_per_chip_w", None),
        ("added_area_mm2", "added_area_mm2"),
        ("limiter", "limiter"),
    )
    out = {}
    for name, column in keys:
        if d is None:
            value = None
        elif name == "tokens_per_s_per_request":
            value = 1e3 / d["t_summed_ms"]
        elif name == "power_per_chip_w":
            value = d["power_w"] / d["n_chips"]
        else:
            value = d[name]
        out[prefix + (column or name)] = value
    return out


def _lifts(c: Constraints, s: Selection) -> list[tuple[str, Constraints, Selection]]:
    """The limits in force, each lifted to its loosest value in turn (the speed target and chip count are not lifted)."""
    lifts = []
    if s.published_range:
        lifts.append(("accuracy evidence", c, replace(s, published_range=False)))
    if c.area_budget_mm2 != float("inf"):
        lifts.append(("area budget", replace(c, area_budget_mm2=float("inf")), s))
    if c.max_stacks < MAX_STACKS:
        lifts.append(("HBM stacks", replace(c, max_stacks=MAX_STACKS), s))
    if set(c.hbm_generations) != set(GENERATION_NAMES):
        lifts.append(("HBM generations", replace(c, hbm_generations=GENERATION_NAMES), s))
    if c.power_cap_w is not None:
        lifts.append(("power cap", replace(c, power_cap_w=None), s))
    return lifts


class _Workload:
    """The designs of one workload under each set of allowed HBM configurations, and the selection among them."""

    def __init__(self, model, context: int, batch: int, c: Constraints, grid: SweepGrid, sram_bandwidth: float, params: CostParams):
        self.model, self.context, self.batch = model, context, batch
        self.grid = replace(grid, sram_bandwidths=(sram_bandwidth,), peak_flops=(c.peak_flops,), n_chips=c.n_chips)
        self.params = params
        self._designs: dict = {}
        self._baseline: dict | None = None

    def fits(self) -> bool:
        """Whether any KV format of the grid fits the workload in the HBM of the chip count."""
        hw = replace(BASELINE, n_chips=self.grid.n_chips)
        g = self.grid
        return any(fits_in_hbm(decode_step(self.model, self.context, self.batch, f, None, g.bytes_per_weight, g.speculative), hw) for f in g.kv_formats)

    def designs(self, generations: tuple[str, ...], stacks: int) -> list[dict]:
        key = (generations, stacks)
        if key not in self._designs:
            self._designs[key] = sweep_workload(self.model, self.context, self.batch, self.grid.restricted(generations, stacks), self.params)
        return self._designs[key]

    def baseline(self) -> dict:
        """The baseline design (five HBM3 stacks and the H100 SRAM, BF16 with dense reads) on the same chips and peak compute."""
        if self._baseline is None:
            grid = replace(
                self.grid,
                kv_formats=(BF16,),
                sparsity_budgets=(None,),
                sram_mib=(BASELINE.sram_capacity / MiB,),
                hbm_bandwidths=(BASELINE.hbm_bandwidth,),
                hbm_configs=None,
                hbm_generations=HBM_GENERATIONS,
                max_stacks=MAX_STACKS,
            )
            (self._baseline,) = sweep_workload(self.model, self.context, self.batch, grid, self.params)
        return self._baseline

    def pick(self, c: Constraints, s: Selection) -> tuple[str, dict, dict] | None:
        """(winning class, its design, best combined design) under the constraints, or None if no design qualifies.

        Designs with less HBM bandwidth than the baseline compete only under a power cap or if the constraints exclude the
        baseline's HBM. A design that is below the baseline only in SRAM (32 MiB against 37.5 MiB) never competes.
        """
        rows = self.designs(c.hbm_generations, c.max_stacks)
        rows = [r for r in rows if not r["downgrade"] or r["hbm_bw_tbs"] < BASELINE.hbm_bandwidth / 1e12]
        if c.power_cap_w is not None:
            rows = [r for r in rows if r["power_w"] / r["n_chips"] <= c.power_cap_w]
        if s.speed_target is not None:
            rows = [r for r in rows if 1e3 / r["t_summed_ms"] >= s.speed_target]
        winner, best = winning_class(rows, c.area_budget_mm2, s.ranking, s.published_range, c.admits_below_baseline)
        combined = best["any"]
        if winner is None:
            return None if combined is None else ("combined", combined, combined)
        design = best[winner]
        return ("baseline" if design["interventions"] == "none" else winner), design, combined

    def best_lift(self, c: Constraints, s: Selection, design: dict, combined: bool = False) -> tuple[str, Constraints, Selection] | None:
        """The lifting of one limit that improves the ranking metric of `design` the most, or None if none does.

        `design` is the winner under (`c`, `s`), or with `combined` the best design over all classes together.
        """
        value = rank_key(design, s.ranking)[0]
        gains = []
        for name, lifted_c, lifted_s in _lifts(c, s):
            picked = self.pick(lifted_c, lifted_s)
            if picked is not None:
                gain = (rank_key(picked[2 if combined else 1], s.ranking)[0] - value) / abs(value)
                if gain > GAIN_TOLERANCE:
                    gains.append((gain, name, lifted_c, lifted_s))
        return max(gains, key=lambda g: g[:2])[1:] if gains else None

    def binding(self, c: Constraints, s: Selection, design: dict) -> str:
        """Binding limit of `design`, the winner under (`c`, `s`): see the module docstring."""
        lift = self.best_lift(c, s, design)
        if lift:
            return lift[0]
        if not self.baseline()["feasible"]:
            return "capacity"
        return LIMITER_NAMES[design["limiter"]] if s.ranking == "throughput" else ENERGY_TERM_NAMES[design["energy_dominant"]]

    def unreachable(self, c: Constraints, s: Selection) -> tuple[str, bool | None]:
        """Binding limit of the fastest design, and whether lifting it (if it is a constraint) reaches the speed target."""
        fastest = replace(s, ranking="throughput", speed_target=None)
        _, _, combined = self.pick(c, fastest)  # the fastest design is the best over all classes together
        lift = self.best_lift(c, fastest, combined, combined=True)
        if lift is None:
            return LIMITER_NAMES[combined["limiter"]], None
        name, lifted_c, lifted_s = lift
        return name, self.pick(lifted_c, replace(s, published_range=lifted_s.published_range)) is not None

    def cell(self, c: Constraints, s: Selection) -> Cell:
        name = self.model.name

        def empty(reason: str, lifting_reaches_target: bool | None = None) -> Cell:
            return Cell(name, self.context, self.batch, s.ranking, None, None, None, self.baseline(), False, None, reason, lifting_reaches_target)

        if not self.fits():
            return empty("does not fit")
        unrestricted = replace(s, published_range=False, speed_target=None)
        if self.pick(c, unrestricted) is None:
            lifted = [n for n, lifted_c, lifted_s in _lifts(c, unrestricted) if self.pick(lifted_c, lifted_s) is not None]
            return empty("no design allowed: " + (", ".join(lifted) or "constraints together"))
        if s.published_range and self.pick(c, replace(s, speed_target=None)) is None:
            return empty("none within range")
        picked = self.pick(c, s)
        if picked is None:
            limit, lifting_reaches = self.unreachable(c, s)
            return empty("target not reachable: " + limit, lifting_reaches)
        winner, design, combined = picked
        base = self.baseline()
        return Cell(name, self.context, self.batch, s.ranking, winner, design, combined, base, not base["feasible"], self.binding(c, s, design), None)


def regime_maps(
    selections: tuple[Selection, ...] = (Selection(),),
    constraints: Constraints = Constraints(),
    grid: SweepGrid = EXTENDED_GRID,
    sram_bandwidth: float = MAP_SRAM_BANDWIDTH,
    params: CostParams = NOMINAL,
) -> dict[Selection, RegimeMap]:
    """One regime map per selection, for the workloads of `grid` under `constraints` (one chip count).

    The designs of a workload are evaluated once and shared by the selections. `sram_bandwidth` is the SRAM-bandwidth
    scenario (SRAM bandwidth costs no area in the model, so it is held fixed).
    """
    cells: dict[Selection, dict] = {s: {} for s in selections}
    for model in grid.models:
        for context in grid.contexts:
            for batch in grid.batches:
                workload = _Workload(model, context, batch, constraints, grid, sram_bandwidth, params)
                for s in selections:
                    cells[s][(model.name, context, batch)] = workload.cell(constraints, s)
    allowed = grid.restricted(constraints.hbm_generations, constraints.max_stacks)
    bandwidths = tuple(sorted({bw / 1e12 for bw, _ in allowed.hbm_options()}))
    return {
        s: RegimeMap(constraints, s, tuple(m.name for m in grid.models), grid.contexts, grid.batches, cells[s], bandwidths)
        for s in selections
    }


def regime_map(
    constraints: Constraints = Constraints(),
    selection: Selection = Selection(),
    grid: SweepGrid = EXTENDED_GRID,
    sram_bandwidth: float = MAP_SRAM_BANDWIDTH,
    params: CostParams = NOMINAL,
) -> RegimeMap:
    """The regime map for one selection (see `regime_maps`)."""
    return regime_maps((selection,), constraints, grid, sram_bandwidth, params)[selection]


def write_csv(path: Path, maps: list[RegimeMap]) -> int:
    """Write the cells of `maps` to `path`, one row per cell; returns the number of rows."""
    rows = [row for m in maps for row in m.rows()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def describe(m: RegimeMap) -> str:
    c, s = m.constraints, m.selection
    parts = [
        f"{c.n_chips} chip{'s' if c.n_chips > 1 else ''}",
        f"area budget {c.area_budget_mm2:g} mm²",
        f"up to {c.max_stacks} HBM stacks",
        "HBM generations " + ", ".join(c.hbm_generations),
        f"peak compute {c.peak_flops / 1e12:g} TFLOP/s",
    ]
    if c.power_cap_w is not None:
        parts.append(f"power cap {c.power_cap_w:g} W per chip")
    parts.append(f"ranked by {s.ranking}")
    parts.append("published accuracy range only" if s.published_range else "no accuracy restriction")
    if s.speed_target is not None:
        parts.append(f"speed target {s.speed_target:g} tokens/s per request")
    return "; ".join(parts)


def _generations(text: str) -> tuple[str, ...]:
    """Comma-separated generation names, in any case, as canonical names."""
    names = {n.upper(): n for n in GENERATION_NAMES}
    out = []
    for part in text.split(","):
        if part.strip().upper() not in names:
            raise argparse.ArgumentTypeError(f"unknown HBM generation {part.strip()!r}; choose from {', '.join(GENERATION_NAMES)}")
        out.append(names[part.strip().upper()])
    return tuple(out)


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive; got {text}")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", type=int, choices=CHIP_COUNTS, default=1, help="chip count (default: 1)")
    parser.add_argument("--area", type=float, default=MAP_AREA_BUDGET_MM2, help="area budget, added mm² per chip, not negative (default: 100)")
    parser.add_argument("--stacks", type=int, choices=range(1, MAX_STACKS + 1), default=MAX_STACKS, help=f"maximum HBM stacks per chip (default: {MAX_STACKS})")
    parser.add_argument(
        "--generations", type=_generations, default=GENERATION_NAMES, help=f"allowed HBM generations, comma-separated, any case (default: {','.join(GENERATION_NAMES)})"
    )
    parser.add_argument("--power-cap", type=_positive, default=None, help="average power cap per chip, W (default: none)")
    parser.add_argument("--peak-tflops", type=_positive, default=BASELINE.peak_flops / 1e12, help="peak compute per chip, TFLOP/s (default: 989)")
    parser.add_argument("--speed-target", type=_positive, default=None, help="minimum decode tokens/s per request (default: none)")
    parser.add_argument("--ranking", choices=(*RANKINGS, "all"), default="throughput", help="ranking (default: throughput)")
    parser.add_argument(
        "--range", dest="range_", choices=("any", "published", "both"), default="any",
        help="any: designs of every KV format; published: only designs inside the published accuracy range; both: print one map of each",
    )
    parser.add_argument("--grid", choices=("extended", "original"), default="extended", help="grid (default: extended)")
    parser.add_argument("--out", type=Path, default=Path("results/maps.csv"), help="CSV file for the cells of every printed map (default: results/maps.csv)")
    parser.add_argument("--summary", action="store_true", help="print the counts quoted in results.md, Section 4.8 (all other options are ignored)")
    args = parser.parse_args(argv)

    if args.summary:
        from kvroofline.dse.map_summary import print_summary

        print_summary()
        return
    try:
        constraints = Constraints(args.area, args.stacks, args.generations, args.chips, args.power_cap, args.peak_tflops * 1e12)
    except ValueError as error:
        parser.error(str(error))
    rankings = RANKINGS if args.ranking == "all" else (args.ranking,)
    ranges = {"any": (False,), "published": (True,), "both": (False, True)}[args.range_]
    selections = tuple(Selection(r, p, args.speed_target) for r in rankings for p in ranges)
    maps = regime_maps(selections, constraints, EXTENDED_GRID if args.grid == "extended" else DEFAULT_GRID)
    for s in selections:
        m = maps[s]
        print(f"\n## {describe(m)}")
        print(f"HBM bandwidths of the grid available (TB/s): {', '.join(f'{b:g}' for b in m.bandwidths_tbs) or 'none'}")
        print(f"\n{m.table()}")
        print("\nCells: " + ", ".join(f"{k} {v}" for k, v in sorted(m.summary().items())))
    print(f"\nWrote {write_csv(args.out, list(maps.values())):,} cells to {args.out}")


if __name__ == "__main__":
    main()
