"""Check the closed forms of `kvroofline.analysis` against the model and the extended sweep (phase 1 plan, Section 5).

Run from the repository root:

    python -m kvroofline.dse.verify_analysis            # report, about 50 s
    python -m kvroofline.dse.verify_analysis --check    # the same, exit status 1 if any check fails

The report separates what each check can and cannot show:

    transcription  every design of the extended grid is recomputed from the closed forms, which use the same
                   inputs and the same expressions as the model. Agreement to rounding shows that the closed
                   forms were transcribed correctly; it does not test the model.
    departures     maximum error of each simplification of the closed forms, one at a time (measured, not assumed).
    collapse       speedup of KV compression against (1 + rho) / (1 + rho / r). With the exact r this is the
                   definition of r; with the nominal r it fails (the informative result).
    ceilings       closest approach of each intervention to its ceiling. The ceilings are bounds that follow
                   from the definitions (S <= tau_0 <= 1 + rho), so "no design exceeds one" is not evidence.
    boundaries     winner of the regime map against rho* = (k - 1) / (1 - k / r), with the margin of each cell.
    independent    checks that reach the closed forms through the model by a different route, at contexts and
                   batch sizes off the grid: energy floor against `step_energy` at B = 10^9; the compute
                   boundaries C_comp, C_inf and the capacity-aware C_inf by bisection on the model's limiter and
                   feasibility; the switch point rho* by bisection on the model's winner; the speedup of KV
                   compression with the SRAM removed, through `evaluate_decode`.
    premise        compute-bound designs of the sweep.
    finite diffs   improvement per mm2 and per W: the closed forms are `metrics` differences, so this is a
                   consistency check; the analytic SRAM derivative is the one independent part.
"""

import argparse
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Callable

from kvroofline.analysis import Design, energy_floor, metrics, ratios, step_time
from kvroofline.analysis.boundaries import (
    best_byte_reduction,
    capacity_context,
    compute_boundary_context,
    compute_context_limit,
    compute_context_limit_fitting,
    crossover_context,
    kv_over_hbm_switch_ratio,
)
from kvroofline.analysis.ceilings import (
    baseline_time_units,
    combined_ceiling,
    compression_speedup,
    hbm_ceiling,
    hbm_speedup,
    sram_ceiling,
    sram_gain_from_capacity,
)
from kvroofline.analysis.efficiency import improvement, sram_speedup_derivative
from kvroofline.analysis.ratios import Ratios, dequant_intensity, gqa_ratio, kv_bytes_per_token, nominal_read_fraction, nominal_stored_size
from kvroofline.analysis.step import bandwidth_ratio, hbm_intensity, hit_share, normalized_step_time, uniform_efficiency
from kvroofline.cost import BASELINE_HBM, HBM_GENERATIONS, MAX_STACKS, HBMConfig, hbm_configurations, step_energy
from kvroofline.dse.grid import AREA_BUDGETS_MM2, EXTENDED_GRID
from kvroofline.dse.select import winning_class
from kvroofline.dse.sweep import sweep_workload
from kvroofline.evidence.compression_range import published_range_label
from kvroofline.memory import BASELINE, chips_needed, evaluate_decode
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.workload import BF16, INT2_KIVI, INT4, KV_FORMATS, LLAMA3_8B, LLAMA3_70B, MODELS, QuestSparsity

MiB = 2**20
BASE_HBM_TBS = BASELINE.hbm_bandwidth / 1e12  # as in the rows of the sweep (`hbm_bw / 1e12`)
GENERATIONS = {g.name: g for g in HBM_GENERATIONS}
BASE_SRAM_MIB = BASELINE.sram_capacity / MiB
MAP_SRAM_BW_TBS = BASELINE.sram_bandwidth / 1e12  # the SRAM-bandwidth scenario of the regime map
MAP_BUDGET_MM2 = AREA_BUDGETS_MM2[1]  # 100 mm2, the area budget of the regime map
LARGE_BATCH = 10**9  # stands for B -> infinity
SCORE_KEPT = 0.98
BOUNDARY_SETS = {"HBM3 and HBM3E (to 6 TB/s)": ("HBM3", "HBM3E"), "all generations (to 12 TB/s)": tuple(GENERATIONS)}  # allowed HBM generations
TRANSCRIPTION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Check:
    """One assertion of the verification: what was compared, whether it held, and the numbers."""

    name: str
    ok: bool
    detail: str


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else abs(a)


@dataclass
class Stat:
    """Running maximum, mean and location of an error or a ratio."""

    n: int = 0
    total: float = 0.0
    best: float = -math.inf
    where: object = None
    smallest: float = math.inf

    def add(self, value: float, where: object = None) -> None:
        self.n += 1
        self.total += value
        self.smallest = min(self.smallest, value)
        if value > self.best:
            self.best, self.where = value, where

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else float("nan")


def hbm_of(row: dict) -> HBMConfig:
    return HBMConfig(GENERATIONS[row["hbm_generation"]], row["hbm_stacks"])


def design_of(row: dict) -> Design:
    hw = replace(
        BASELINE,
        name="sweep",
        peak_flops=row["peak_tflops"] * 1e12,
        sram_capacity=row["sram_mib"] * MiB,
        sram_bandwidth=row["sram_bw_tbs"] * 1e12,
        hbm_bandwidth=row["hbm_bw_tbs"] * 1e12,
        n_chips=row["n_chips"],
    )
    budget = row["sparsity_budget"]
    return Design(KV_FORMATS[row["kv_format"]], None if budget == 0 else QuestSparsity(token_budget=budget), hw, hbm_of(row))


def baseline_design(sram_bw_tbs: float) -> Design:
    return Design(hw=replace(BASELINE, sram_bandwidth=sram_bw_tbs * 1e12))


def no_sram(hw):
    return replace(hw, sram_capacity=0)


def approximate(r: Ratios, model, kv_format, sparsity, s_mode: str = "exact", f_mode: str = "exact") -> Ratios:
    """Ratios with s and f replaced by a simple approximation: s = bits / 16 or b_eff / 16, f = budget / C."""
    s = {"exact": r.stored_size, "nominal": nominal_stored_size(kv_format), "effective": kv_format.effective_bits / 16}[s_mode]
    if not kv_format.is_quantized:
        s = r.stored_size
    f = r.read_fraction if f_mode == "exact" else nominal_read_fraction(sparsity, r.context)
    footprint = r.batch * r.context * kv_bytes_per_token(model) * s
    return replace(
        r,
        stored_size=s,
        read_fraction=f,
        kv_footprint_bytes=footprint,
        kv_traffic_bytes=footprint * f,
        attn_intensity=gqa_ratio(model) / s,
        dequant_intensity=dequant_intensity(kv_format, r.context, s),
    )


def approximate_time(r: Ratios, variant: str) -> float:
    """Step time under a simplification that is not a change of s or f."""
    rho, h, q = r.traffic_ratio, hit_share(r), bandwidth_ratio(r)
    tau_c = (r.batch + r.kv_intensity * rho) / r.ridge_point
    if variant == "no_dequant_flops":
        tau_c = (r.batch + r.attn_intensity * rho) / r.ridge_point
    elif variant == "no_attention_flops":
        tau_c = r.batch / r.ridge_point
    elif variant == "no_sram":
        h = 0.0
    elif variant == "memory_only":
        tau_c = 0.0
    if not uniform_efficiency(r):  # one efficiency per traffic class: the variants differ in h and tau_c only
        eta_w, eta_kv, eta_c = r.hw.efficiency, r.hw.eta_kv, r.hw.eta_compute
        tau = max(tau_c / eta_c, 1 / eta_w + rho * (1 - h) / eta_kv + rho * h / q / eta_kv)
        return tau * r.weight_bytes / (r.hw.n_chips * r.hw.hbm_bandwidth)
    tau = normalized_step_time(rho, h, q, tau_c)
    return tau * r.weight_bytes / (r.hw.n_chips * r.hw.hbm_bandwidth) / r.hw.efficiency


@dataclass
class Report:
    exact: dict = field(default_factory=lambda: defaultdict(Stat))
    designs: int = 0
    departures: dict = field(default_factory=lambda: defaultdict(Stat))
    departures_affected: dict = field(default_factory=lambda: defaultdict(Stat))
    multichip: Stat = field(default_factory=Stat)
    collapse: list = field(default_factory=list)  # (model, fmt, budget, context, batch, rho0, S_sweep, S_curve, S_curve_nominal)
    ceilings: dict = field(default_factory=lambda: defaultdict(Stat))  # S / ceiling
    gain_share: dict = field(default_factory=lambda: defaultdict(Stat))  # (S - 1) / (ceiling - 1)
    sram_max: tuple | None = None
    compute_rows: list = field(default_factory=list)
    compute_mismatch: Counter = field(default_factory=Counter)
    cells: dict = field(default_factory=dict)  # (model, context, batch) -> rows at the map SRAM bandwidth
    energy_rows: dict = field(default_factory=dict)
    chip_counts: dict = field(default_factory=lambda: defaultdict(Stat))  # chips -> relative error of throughput and energy
    fd: dict = field(default_factory=lambda: defaultdict(Stat))
    fd_derivative: Stat = field(default_factory=Stat)


# ---------------------------------------------------------------------------- per-workload passes of the sweep


def check_transcription(rep: Report, model, context, batch, rows) -> None:
    for row in rows:
        design = design_of(row)
        m = metrics(model, context, batch, design)
        r = m.ratios
        rep.designs += 1
        key = (row["model"], context, batch, row["kv_format"], row["sparsity_budget"], row["sram_mib"], row["hbm_bw_tbs"])
        pairs = {
            "throughput": (m.throughput, row["throughput"]),
            "step time, summed": (m.step_time * 1e3, row["t_summed_ms"]),
            "step time, overlapped": (step_time(r, overlapped=True) * 1e3, row["t_overlapped_ms"]),
            "energy per token": (m.energy_per_token * 1e3, row["energy_per_token_mj"]),
            "energy, weights": (m.energy.weights * 1e3, row["e_weights_mj"]),
            "energy, KV": (m.energy.kv * 1e3, row["e_kv_mj"]),
            "energy, compute": (m.energy.compute * 1e3, row["e_compute_mj"]),
            "energy, static": (m.energy.static * 1e3, row["e_static_mj"]),
            "SRAM hit share": (hit_share(r), row["alpha"]),
            "FLOP per HBM byte": (hbm_intensity(r), row["ai_hbm"]),
        }
        for name, (a, b) in pairs.items():
            rep.exact[name].add(rel(a, b), key)
        if row["feasible"]:
            check_departures(rep, model, context, batch, design, row)


def check_departures(rep: Report, model, context, batch, design: Design, row: dict) -> None:
    exact_r = ratios(model, context, batch, design.kv_format, design.sparsity, design.hw)
    t_ref = row["t_summed_ms"] * 1e-3
    quantized, sparse = design.kv_format.is_quantized, design.sparsity is not None
    variants = {
        "s = b_eff / 16 (no residual window)": (approximate(exact_r, model, design.kv_format, design.sparsity, "effective"), quantized),
        "s = bits / 16 (no metadata, no window)": (approximate(exact_r, model, design.kv_format, design.sparsity, "nominal"), quantized),
        "f = budget / C": (approximate(exact_r, model, design.kv_format, design.sparsity, f_mode="nominal"), sparse),
        "s = bits / 16 and f = budget / C": (
            approximate(exact_r, model, design.kv_format, design.sparsity, "nominal", "nominal"), quantized or sparse),
    }
    for name, (ar, affected) in variants.items():
        err = rel(step_time(ar), t_ref)
        rep.departures[name].add(err, row)
        if affected:
            rep.departures_affected[name].add(err, row)
    for name in ("no_dequant_flops", "no_attention_flops", "no_sram", "memory_only"):
        err = rel(approximate_time(exact_r, name), t_ref)
        rep.departures[name].add(err, row)
        if err > 0:
            rep.departures_affected[name].add(err, row)
    err = rel(row["t_overlapped_ms"], row["t_summed_ms"])
    rep.departures["overlapped bound against summed bound"].add(err, row)
    rep.departures_affected["overlapped bound against summed bound"].add(err, row)
    if row["n_chips"] > 1:
        one = ratios(model, context, batch, design.kv_format, design.sparsity, replace(design.hw, n_chips=1))
        rep.multichip.add(abs(row["throughput"] / (row["n_chips"] * batch / step_time(one)) - 1), row)


def is_base_hbm_sram(row) -> bool:
    return hbm_of(row) == BASELINE_HBM and row["sram_mib"] == BASE_SRAM_MIB


def add_ceiling(rep: Report, name: str, speedup: float, ceiling: float, where: object) -> None:
    rep.ceilings[name].add(speedup / ceiling, where)
    if ceiling > 1 + 1e-9:
        rep.gain_share[name].add((speedup - 1) / (ceiling - 1), where)


def check_collapse_and_ceilings(rep: Report, model, context, batch, rows) -> None:
    for sram_bw in sorted({r["sram_bw_tbs"] for r in rows}):
        scenario = [r for r in rows if r["sram_bw_tbs"] == sram_bw]
        base_row = next(r for r in scenario if r["kv_format"] == "BF16" and r["sparsity_budget"] == 0 and is_base_hbm_sram(r))
        if not base_row["feasible"]:
            continue
        base = baseline_design(sram_bw)
        b = ratios(model, context, batch, base.kv_format, None, base.hw)
        rho0 = b.traffic_ratio
        for row in scenario:
            if not row["feasible"] or row["interventions"] == "none":
                continue
            s_sweep = row["throughput"] / base_row["throughput"]
            used = row["interventions"].split("+")
            d = design_of(row)
            ar = ratios(model, context, batch, d.kv_format, d.sparsity, d.hw)
            where = (model.name, context, batch, row["kv_format"], row["sparsity_budget"], row["sram_mib"], row["hbm_bw_tbs"], sram_bw)
            if used == ["kv"] and not row["downgrade"]:
                nominal = approximate(ar, model, d.kv_format, d.sparsity, "nominal", "nominal")
                rep.collapse.append((
                    model.name, row["kv_format"], row["sparsity_budget"], context, batch, rho0, s_sweep,
                    compression_speedup(rho0, 1 / (ar.stored_size * ar.read_fraction)),
                    compression_speedup(rho0, 1 / (nominal.stored_size * nominal.read_fraction)),
                ))
                add_ceiling(rep, "KV compression", s_sweep, 1 + rho0, where)
            if used == ["hbm"] and not row["downgrade"]:
                k = row["hbm_bw_tbs"] / BASE_HBM_TBS
                add_ceiling(rep, "higher HBM bandwidth", s_sweep, hbm_ceiling(b, k), where)
                rep.exact["speedup of higher HBM bandwidth, closed form"].add(rel(s_sweep, hbm_speedup(b, k)), where)
            if used == ["sram"] and not row["downgrade"]:
                q = sram_bw / BASE_HBM_TBS
                add_ceiling(rep, "larger SRAM", s_sweep, sram_ceiling(rho0, q, hit_share(b)), where)
                if rep.sram_max is None or s_sweep > rep.sram_max[0]:
                    x, x0 = row["sram_mib"] * MiB / b.weight_bytes, BASE_SRAM_MIB * MiB / b.weight_bytes
                    rep.sram_max = (s_sweep, where, sram_gain_from_capacity(rho0, x, x0, q))
            if not row["downgrade"]:
                add_ceiling(rep, "any design", s_sweep, combined_ceiling(b, row["hbm_bw_tbs"] / BASE_HBM_TBS), where)


def check_premise(rep: Report, model, context, batch, rows) -> None:
    for row in rows:
        compute = row["limiter"] == "compute"
        if compute:
            rep.compute_rows.append((model.name, context, batch, row["kv_format"], row["sparsity_budget"], row["hbm_bw_tbs"], row["n_chips"], row["feasible"]))
        d = design_of(row)
        r = ratios(model, context, batch, d.kv_format, d.sparsity, d.hw)
        if r.compute_bound != compute:  # I >= R with every KV byte counted as an HBM byte
            rep.compute_mismatch["I >= R disagrees with the limiter"] += 1
            rep.compute_mismatch["of which the SRAM tier is in play (hit share > 0)"] += hit_share(r) > 0


def check_efficiency(rep: Report, model, context, batch, rows) -> None:
    """Closed-form improvement against differences between adjacent sweep points (SRAM bandwidth of the map)."""
    scenario = [r for r in rows if r["sram_bw_tbs"] == MAP_SRAM_BW_TBS and r["feasible"]]
    index = {(r["kv_format"], r["sparsity_budget"], r["sram_mib"], r["hbm_generation"], r["hbm_stacks"]): r for r in scenario}
    sram_values = list(EXTENDED_GRID.sram_mib)
    base_hbm = (BASELINE_HBM.generation.name, BASELINE_HBM.stacks)
    pairs = []
    for fmt, budget in (("BF16", 0), ("INT4", 0), ("INT2-KIVI", 1024)):
        for g in HBM_GENERATIONS:  # one more stack of the same generation
            for n in range(1, MAX_STACKS):
                pairs.append(("HBM stacks", (fmt, budget, BASE_SRAM_MIB, g.name, n), (fmt, budget, BASE_SRAM_MIB, g.name, n + 1)))
        for a, b in zip(sram_values, sram_values[1:]):
            pairs.append(("SRAM size", (fmt, budget, a, *base_hbm), (fmt, budget, b, *base_hbm)))
    for name, ka, kb in pairs:
        if ka not in index or kb not in index:
            continue
        ra, rb = index[ka], index[kb]
        imp = improvement(model, context, batch, design_of(ra), design_of(rb))
        iota = lambda row: row["ai_hbm"] / (row["peak_tflops"] * 1e12 / (row["hbm_bw_tbs"] * 1e12))  # noqa: E731
        sweep = {
            "speedup": rb["throughput"] / ra["throughput"],
            "d_iota": iota(rb) - iota(ra),
            "d_energy_mj": rb["energy_per_token_mj"] - ra["energy_per_token_mj"],
            "d_area_mm2": rb["added_area_mm2"] - ra["added_area_mm2"],
            "d_power_w": rb["power_w"] - ra["power_w"],
        }
        closed = {
            "speedup": imp.speedup,
            "d_iota": imp.d_iota,
            "d_energy_mj": imp.energy_change_mj,
            "d_area_mm2": imp.added_area_mm2,
            "d_power_w": imp.added_power_w,
        }
        for key in sweep:
            rep.fd[key].add(abs(sweep[key] - closed[key]) / max(abs(sweep[key]), 1e-30) if abs(sweep[key]) > 1e-12 else abs(closed[key]), (name, model.name, context, batch, ka, kb))
        if name == "SRAM size" and ka[0] == "BF16":  # dense reads: the derivative is a dense-read formula
            d_a = design_of(ra)
            mid = ratios(model, context, batch, d_a.kv_format, None, replace(d_a.hw, sram_capacity=(ra["sram_mib"] + rb["sram_mib"]) / 2 * MiB))
            if hit_share(mid) < 1 and hit_share(ratios(model, context, batch, d_a.kv_format, None, design_of(rb).hw)) < 1:
                ref_hw = baseline_design(MAP_SRAM_BW_TBS).hw
                base_tau = baseline_time_units(ratios(model, context, batch, d_a.kv_format, None, ref_hw))
                deriv = sram_speedup_derivative(mid.traffic_ratio, hit_share(mid), bandwidth_ratio(mid), mid.kv_footprint_bytes, base_tau)
                fd = (rb["throughput"] - ra["throughput"]) / ((rb["sram_mib"] - ra["sram_mib"]) * MiB)
                base_thr = batch / step_time(ratios(model, context, batch, d_a.kv_format, None, ref_hw))
                rep.fd_derivative.add(rel(deriv, fd / base_thr), (model.name, context, batch, ka, kb))


def collect_cells(rep: Report, model, context, batch, rows_one_chip, rows) -> None:
    """Cells of the regime map (single-chip rows) and the baseline energy rows (smallest chip count that fits)."""
    rep.cells[(model.name, context, batch)] = [r for r in rows_one_chip if r["sram_bw_tbs"] == MAP_SRAM_BW_TBS]
    if model.name == "Llama-3-8B" and context == 131072:
        for r in rows:
            if r["kv_format"] == "BF16" and r["sparsity_budget"] == 0 and is_base_hbm_sram(r) and r["sram_bw_tbs"] == MAP_SRAM_BW_TBS:
                rep.energy_rows[batch] = r


def smallest_chip_rows(model, context, batch, grid, rows_one_chip) -> list[dict]:
    """Every design on the smallest power-of-two chip count (up to 8) that holds its weights and KV cache.

    A sweep evaluates every design on one fixed chip count (`grid.n_chips`). The departure, premise and energy
    statistics below use each design on the smallest chip count that fits, so that they cover multi-chip designs
    without repeating a design: this is the row set of the earlier sweep, which chose that chip count itself. A design
    that fits on no chip count up to 8 keeps its row on one chip (infeasible).
    """
    rows = []
    for fmt in grid.kv_formats:
        for budget in grid.sparsity_budgets:
            sparsity = None if budget is None else QuestSparsity(token_budget=budget)
            n = chips_needed(decode_step(model, context, batch, fmt, sparsity), BASELINE, 8)
            if n in (None, 1):
                rows += [r for r in rows_one_chip if r["kv_format"] == fmt.name and r["sparsity_budget"] == (budget or 0)]
            else:
                rows += sweep_workload(model, context, batch, replace(grid, kv_formats=(fmt,), sparsity_budgets=(budget,), n_chips=n))
    return rows


def check_chip_counts(rep: Report, model, context, batch, grid) -> None:
    """Throughput and energy per token of every design on 2, 4 and 8 chips (map SRAM bandwidth) against the closed forms."""
    for n in (2, 4, 8):
        for row in sweep_workload(model, context, batch, replace(grid, sram_bandwidths=(MAP_SRAM_BW_TBS * 1e12,), n_chips=n)):
            m = metrics(model, context, batch, design_of(row))
            rep.chip_counts[n].add(max(rel(m.throughput, row["throughput"]), rel(m.energy_per_token * 1e3, row["energy_per_token_mj"])))


def run_sweep(grid=EXTENDED_GRID) -> Report:
    rep = Report()
    for model in grid.models:
        for context in grid.contexts:
            for batch in grid.batches:
                rows_one_chip = sweep_workload(model, context, batch, grid)
                rows = smallest_chip_rows(model, context, batch, grid, rows_one_chip)
                check_transcription(rep, model, context, batch, rows)
                check_collapse_and_ceilings(rep, model, context, batch, rows_one_chip)
                check_premise(rep, model, context, batch, rows)
                check_efficiency(rep, model, context, batch, rows_one_chip)
                collect_cells(rep, model, context, batch, rows_one_chip, rows)
                check_chip_counts(rep, model, context, batch, grid)
    return rep


# ---------------------------------------------------------------------------- maps and boundaries


def map_entry(rows: list[dict], generations: tuple[str, ...]) -> tuple[str, float | None]:
    """Regime-map entry of one workload as in results.md: winning class and its speedup over the baseline."""
    rows = [r for r in rows if r["hbm_generation"] in generations]
    winner, best = winning_class(rows, MAP_BUDGET_MM2, "throughput")
    if winner is None:
        return "does not fit", None
    base = next(r for r in rows if r["kv_format"] == "BF16" and r["sparsity_budget"] == 0 and is_base_hbm_sram(r))
    if not base["feasible"]:
        return winner + " (needed to fit)", None
    return winner, best[winner]["throughput"] / base["throughput"]


def grid_byte_reduction(model, context, score_kept=None) -> float:
    """Largest r = 1 / (s f) over the formats and budgets of the extended grid at `context`."""
    return best_byte_reduction(model, context, tuple(KV_FORMATS.values()), tuple(b for b in EXTENDED_GRID.sparsity_budgets if b), score_kept)


def kv_wins(model, context, batch, k_max: float, score_kept=None) -> bool:
    """rho > rho* for the baseline workload, with r the best byte reduction of the grid at this context."""
    switch = kv_over_hbm_switch_ratio(k_max, grid_byte_reduction(model, context, score_kept))
    return switch is not None and ratios(model, context, batch).traffic_ratio > switch


def switch_context(model, batch, k_max: float, low: int, high: int) -> float:
    """Context in (low, high] where the traffic ratio of the baseline reaches rho*(r_best(C)); both vary with C."""
    for _ in range(40):
        mid = (low + high) // 2
        if mid in (low, high):
            break
        low, high = (low, mid) if kv_wins(model, mid, batch, k_max) else (mid, high)
    return float(high)


def predicted_entry(model, context, batch, k_max: float) -> str:
    """Winner predicted by the closed forms: capacity wall C2, then rho against the switch point rho*."""
    if capacity_context(model, batch, KV_FORMATS["BF16"]) >= context:
        return "kv" if kv_wins(model, context, batch, k_max) else "hbm"
    return "kv (needed to fit)" if capacity_context(model, batch, KV_FORMATS["INT2-KIVI"]) >= context else "does not fit"


def boundary_report(rep: Report, generations: tuple[str, ...]) -> dict:
    """Map entries against the prediction. The margin of a cell is |ln(rho / rho*)|, the distance from the switch point.

    `generations` are the allowed HBM generations; the largest bandwidth factor k is that of six stacks of the newest.
    """
    k_max = max(c.bandwidth for c in hbm_configurations(tuple(GENERATIONS[g] for g in generations))) / BASELINE.hbm_bandwidth
    mismatches, margins, first_kv_rows = [], [], []
    contexts = EXTENDED_GRID.contexts
    for model in EXTENDED_GRID.models:
        for batch in EXTENDED_GRID.batches:
            first_kv = None
            for context in contexts:
                entry, _ = map_entry(rep.cells[(model.name, context, batch)], generations)
                predicted = predicted_entry(model, context, batch, k_max)
                actual = entry.split(" (")[0].lower() if "needed" not in entry else "kv (needed to fit)"
                if entry == "does not fit":
                    actual = "does not fit"
                if actual in ("hbm", "kv", "sram"):
                    switch = kv_over_hbm_switch_ratio(k_max, grid_byte_reduction(model, context))
                    if switch is not None:
                        margins.append((abs(math.log(ratios(model, context, batch).traffic_ratio / switch)), model.name, batch, context))
                    if actual == "kv" and first_kv is None:
                        first_kv = context
                if actual != predicted:
                    mismatches.append((model.name, batch, context, actual, predicted))
            c1 = crossover_context(model, batch, KV_FORMATS["BF16"])
            if first_kv is None:
                first_kv_rows.append((model.name, batch, c1, None, None))
            else:
                previous = contexts[contexts.index(first_kv) - 1] if first_kv != contexts[0] else 1
                first_kv_rows.append((model.name, batch, c1, first_kv, switch_context(model, batch, k_max, previous, first_kv)))
    return {"k": k_max, "margins": margins, "mismatches": mismatches, "first KV context": first_kv_rows}


# ---------------------------------------------------------------------------- independent checks (model side, off the grid)


def last_true(predicate: Callable[[int], bool], high: int = 10**8) -> int | None:
    """Largest integer x in [1, high] with `predicate(x)` true, for a predicate that is true up to a threshold; None if false at 1."""
    if not predicate(1):
        return None
    low = 1
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if predicate(mid) else (low, mid)
    return low


def model_compute_bound(model, context, batch, hw, kv_format=BF16, sparsity=None) -> bool:
    return evaluate_decode(model, context, batch, hw, kv_format, sparsity).limiter == "compute"


def smallest_compute_bound_batch(model, context, hw, kv_format, sparsity) -> int | None:
    """Smallest batch size at which the model's limiter is compute, by bisection on the batch (None below LARGE_BATCH)."""
    if not model_compute_bound(model, context, LARGE_BATCH, hw, kv_format, sparsity):
        return None
    low, high = 0, LARGE_BATCH
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if model_compute_bound(model, context, mid, hw, kv_format, sparsity) else (mid, high)
    return high


FLOOR_DESIGNS = (
    (LLAMA3_8B, 131072, BF16, None, {}),
    (LLAMA3_8B, 131072, BF16, None, {"efficiency": 0.5}),
    (LLAMA3_8B, 131072, INT2_KIVI, None, {"n_chips": 4}),
    (LLAMA3_70B, 2048, INT2_KIVI, QuestSparsity(1024), {"hbm_bandwidth": 12e12}),  # the floor is set by compute
    (LLAMA3_70B, 32768, INT4, None, {"efficiency": 0.7, "sram_capacity": 256 * MiB}),
)


def check_energy_floor() -> list[Check]:
    """`energy_floor` against `step_energy` of `evaluate_decode` at B = 10^9."""
    out = []
    for model, context, kv_format, sparsity, changes in FLOOR_DESIGNS:
        hw = replace(BASELINE, **changes)
        floor = energy_floor(ratios(model, context, 1, kv_format, sparsity, hw)).total
        reference = step_energy(evaluate_decode(model, context, LARGE_BATCH, hw, kv_format, sparsity), hw).per_token
        label = f"{model.name} {context} {kv_format.name}{'+Quest' if sparsity else ''} {changes or ''}".strip()
        out.append(Check(f"energy floor, {label}", rel(floor, reference) < 1e-6, f"floor {floor * 1e3:.4f} mJ, model at B = 1e9 {reference * 1e3:.4f} mJ, relative difference {rel(floor, reference):.1e}"))
    return out


COMBINATIONS = tuple((f, sp) for f in KV_FORMATS.values() for sp in (None, QuestSparsity(1024)))


def check_compute_boundaries() -> list[Check]:
    """C_comp and C_inf of `analysis.boundaries` against bisection on the model's limiter, with the SRAM removed.

    The closed forms count every KV byte as an HBM byte, which is exact without SRAM. The last check measures how much the
    37.5 MiB SRAM of the baseline moves C_comp.
    """
    out = []
    spread = 0
    for model in EXTENDED_GRID.models:
        for bw in (5e12, 6e12, 8e12, 10e12, 12e12):  # the HBM bandwidths at which a design is compute-bound in the sweep
            chip = replace(BASELINE, hbm_bandwidth=bw)
            closed = compute_boundary_context(model, 256, chip.peak_flops / bw)
            found = last_true(lambda c: model_compute_bound(model, c, 256, no_sram(chip)))
            out.append(Check(f"C_comp, {model.name}, {bw / 1e12} TB/s, B=256", found is not None and abs(found - closed) <= 1, f"closed {closed:,.1f}, model {found}"))
            with_sram = last_true(lambda c: model_compute_bound(model, c, 256, chip))
            spread = max(spread, abs(with_sram - found))
    out.append(Check("C_comp with the baseline SRAM moves by at most 2 tokens", spread <= 2, f"largest shift {spread} tokens"))
    chip = replace(BASELINE, hbm_bandwidth=12e12)
    for model in EXTENDED_GRID.models:
        for kv_format, sparsity in COMBINATIONS:
            closed = compute_context_limit(model, chip.peak_flops / chip.hbm_bandwidth, kv_format, sparsity)
            found = last_true(lambda c: model_compute_bound(model, c, LARGE_BATCH, no_sram(chip), kv_format, sparsity), high=10**8)
            out.append(Check(f"C_inf, {model.name}, {kv_format.name}{'+Quest' if sparsity else ''}, 12 TB/s", abs(found - closed) <= 1, f"closed {closed:,.1f}, model {found:,}"))
    return out


def check_capacity_aware_limit() -> list[Check]:
    """`compute_context_limit_fitting`: at 5% below it the smallest compute-bound batch (an integer, by bisection on the model's limiter) fits in the model's HBM check, at 5% above it does not."""
    out = []
    for model in EXTENDED_GRID.models:
        for n_chips in (1, 8):
            chip = replace(BASELINE, hbm_bandwidth=12e12, n_chips=n_chips)
            for kv_format, sparsity in COMBINATIONS:
                limit = compute_context_limit_fitting(model, chip, kv_format, sparsity)
                verdicts = []
                for factor in (0.95, 1.05):
                    context = round(limit * factor)
                    batch = smallest_compute_bound_batch(model, context, no_sram(chip), kv_format, sparsity)
                    verdicts.append(batch is not None and evaluate_decode(model, context, batch, chip, kv_format, sparsity).feasible)
                out.append(Check(f"fitting C_inf, {model.name}, {n_chips} chips, {kv_format.name}{'+Quest' if sparsity else ''}", verdicts == [True, False], f"limit {limit:,.0f}; fits at 0.95 and 1.05 of it: {verdicts}"))
    return out


def model_kv_wins(model, context, batch, k: float, score_kept: float | None) -> bool:
    """Whether the best KV design of the grid (inside the published range if `score_kept`) beats k times the HBM bandwidth in the model.

    Both are evaluated with `evaluate_decode` without SRAM, so that the closed form (no SRAM) is the exact comparison.
    """
    base = no_sram(BASELINE)
    fast = replace(base, hbm_bandwidth=k * BASELINE.hbm_bandwidth)
    hbm = evaluate_decode(model, context, batch, fast).throughput
    kv = 0.0
    for kv_format, sparsity in ((f, sp) for f in KV_FORMATS.values() for sp in (None, *(QuestSparsity(b) for b in EXTENDED_GRID.sparsity_budgets if b))):
        if score_kept is not None and published_range_label(kv_format, sparsity, context, min_retention=score_kept) not in ("uncompressed", "within"):
            continue
        kv = max(kv, evaluate_decode(model, context, batch, base, kv_format, sparsity).throughput)
    return kv > hbm


def check_switch_point() -> list[Check]:
    """rho* of `analysis.boundaries` against the model's winner.

    Unrestricted: the smallest integer context at which the best KV design wins in the model, by bisection; there the closed
    forms must give rho(C) = rho*(k, r_best(C)) up to the step of one token. r_best changes with C (the best design
    changes), so rho* moves in steps between contexts, and the match is up to one such step. Published range: the model winner
    against rho > rho* in every grid context up to 32K, where the range ends for every format.
    """
    out = []
    for k, label in ((6e12 / BASELINE.hbm_bandwidth, "6 TB/s"), (12e12 / BASELINE.hbm_bandwidth, "12 TB/s")):
        worst = 0.0
        for model in EXTENDED_GRID.models:
            for batch in EXTENDED_GRID.batches:
                found = last_true(lambda c: not model_kv_wins(model, c, batch, k, None), high=10**7)
                c_x = found + 1
                rho = ratios(model, c_x, batch).traffic_ratio
                switch = kv_over_hbm_switch_ratio(k, grid_byte_reduction(model, c_x))
                worst = max(worst, rel(rho, switch))
        out.append(Check(f"switch point by bisection, unrestricted, {label}", worst < 2e-3, f"largest |rho / rho* - 1| at the model's switch context: {worst:.1e}"))
        disagree = []
        for model in EXTENDED_GRID.models:
            for batch in EXTENDED_GRID.batches:
                for context in (c for c in EXTENDED_GRID.contexts if c <= 32768):
                    if model_kv_wins(model, context, batch, k, SCORE_KEPT) != kv_wins(model, context, batch, k, SCORE_KEPT):
                        disagree.append((model.name, batch, context))
        out.append(Check(f"switch point, published range, {label}", not disagree, f"cells where the model winner differs from rho > rho*: {disagree}"))
    return out


def check_sram_tier_collapse() -> list[Check]:
    """Speedup of KV compression over the baseline through `evaluate_decode`, against (1 + rho) / (1 + rho / r).

    Without SRAM the speedup equals the curve; with the baseline SRAM the deviation is the effect of the SRAM tier.
    """
    exact, with_sram = Stat(), Stat()
    base_sram, base_none = BASELINE, no_sram(BASELINE)
    for model in EXTENDED_GRID.models:
        for context in EXTENDED_GRID.contexts:
            for batch in EXTENDED_GRID.batches:
                rho0 = ratios(model, context, batch).traffic_ratio
                for kv_format, sparsity in COMBINATIONS:
                    if kv_format is BF16 and sparsity is None:
                        continue
                    r = ratios(model, context, batch, kv_format, sparsity)
                    curve = compression_speedup(rho0, 1 / (r.stored_size * r.read_fraction))
                    for hw, stat in ((base_none, exact), (base_sram, with_sram)):
                        speedup = evaluate_decode(model, context, batch, hw, kv_format, sparsity).throughput / evaluate_decode(model, context, batch, hw).throughput
                        stat.add(speedup / curve - 1, (model.name, context, batch, kv_format.name, bool(sparsity)))
    return [
        Check("KV compression speedup without SRAM equals the curve", max(abs(exact.best), abs(exact.smallest)) < 1e-12, f"{exact.n} designs, deviation from {exact.smallest:+.1e} to {exact.best:+.1e}"),
        Check("with the baseline SRAM the deviation stays below 0.3%", max(abs(with_sram.best), abs(with_sram.smallest)) < 3e-3, f"deviation from {with_sram.smallest:+.4f} to {with_sram.best:+.4f}"),
    ]


def independent_checks() -> list[Check]:
    return check_energy_floor() + check_compute_boundaries() + check_capacity_aware_limit() + check_switch_point() + check_sram_tier_collapse()


# ---------------------------------------------------------------------------- printing and assertions


def print_section(title: str) -> None:
    print(f"\n== {title} ==")


def sweep_checks(rep: Report, boundaries: dict) -> list[Check]:
    """Assertions on the sweep pass (the thresholds are loose relative to the observed values)."""
    out = [Check(f"transcription, {name}", st.best < TRANSCRIPTION_TOLERANCE, f"max relative error {st.best:.1e}") for name, st in rep.exact.items()]
    exact_dev = [abs(e[6] / e[7] - 1) for e in rep.collapse]
    out.append(Check("collapse with the exact r within 0.3%", max(exact_dev) < 3e-3, f"max deviation {max(exact_dev):.4f}"))
    out += [Check(f"ceiling, {name}", st.best <= 1 + 1e-9, f"largest S / ceiling {st.best:.12f}") for name, st in rep.ceilings.items()]
    for label, info in boundaries.items():
        out.append(Check(f"regime map against rho*, {label}", not info["mismatches"], f"mismatches: {info['mismatches']}"))
    limits: dict = {}
    above = 0
    for model_name, context, _, fmt, budget, hbm, *_ in rep.compute_rows:
        key = (model_name, fmt, budget, hbm)
        if key not in limits:
            limits[key] = compute_context_limit(MODELS[model_name], BASELINE.peak_flops / (hbm * 1e12), KV_FORMATS[fmt], QuestSparsity(budget) if budget else None)
        above += limits[key] is not None and context > limits[key]
    out.append(Check("no compute-bound design above C_inf", above == 0, f"{above} of {len(rep.compute_rows):,}"))
    out.append(Check("I >= R disagrees with the limiter only where the SRAM tier is in play", rep.compute_mismatch["I >= R disagrees with the limiter"] == rep.compute_mismatch["of which the SRAM tier is in play (hit share > 0)"], str(dict(rep.compute_mismatch))))
    out += [Check(f"transcription on {n} chips (every design, map SRAM bandwidth)", st.best < TRANSCRIPTION_TOLERANCE, f"max relative error {st.best:.1e} over {st.n:,} designs") for n, st in rep.chip_counts.items()]
    out += [Check(f"finite difference, {key}", st.best < 1e-8, f"max relative error {st.best:.1e}") for key, st in rep.fd.items()]
    out.append(Check("SRAM derivative against the finite difference", rep.fd_derivative.best < 1e-3, f"max relative error {rep.fd_derivative.best:.1e}"))
    return out


def print_report(rep: Report, boundaries: dict, independent: list[Check]) -> None:
    n_workloads = len(EXTENDED_GRID.models) * len(EXTENDED_GRID.contexts) * len(EXTENDED_GRID.batches)

    print_section("1. Transcription (every design of the extended grid, on the smallest chip count that fits)")
    print(f"designs checked: {rep.designs:,}")
    for name, st in rep.exact.items():
        print(f"  max relative error, {name}: {st.best:.2e}")

    for n, st in rep.chip_counts.items():
        print(f"  {n} chips, every design at SRAM bandwidth {MAP_SRAM_BW_TBS:g} TB/s ({st.n:,} designs): max relative error, throughput and energy per token: {st.best:.2e}")

    print_section("2. Departures of each simplification (step-time error over feasible designs)")
    for name, st in rep.departures.items():
        aff, row = rep.departures_affected[name], st.where
        loc = f"{row['model']} {row['context']} B={row['batch']} {row['kv_format']} budget {row['sparsity_budget']}" if row else ""
        print(f"  {name}: max {st.best:.3e}; over affected designs ({aff.n:,}) mean {aff.mean:.3e}, max {aff.best:.3e}  [{loc}]")
    print(f"  multi-chip rows: throughput of n chips against n times the one-chip closed form: max deviation {rep.multichip.best:.3e} over {rep.multichip.n:,} rows")

    print_section("3. Collapse of the speedup of KV compression")
    points = rep.collapse
    print(f"  points: {len(points):,} (baseline fits one chip, single-chip KV-only designs at baseline HBM and SRAM, four SRAM bandwidths)")
    for tag, idx in (("exact r", 7), ("nominal r (bits / 16, budget / C)", 8)):
        dev = [abs(e[6] / e[idx] - 1) for e in points]
        print(f"  {tag}: max |S_sweep / S_curve - 1| {max(dev):.4f}, mean {sum(dev) / len(dev):.4f}")
    nominal_by_format = defaultdict(list)
    for e in points:
        nominal_by_format[(e[1], e[2] > 0)].append(abs(e[6] / e[8] - 1))
    print("  nominal r, max deviation by format (with Quest): " + "; ".join(f"{f}{'+Quest' if q else ''} {max(v):.3f}" for (f, q), v in sorted(nominal_by_format.items())))
    deviation = [e[6] / e[7] - 1 for e in points]
    print(f"  S_sweep / S_curve(exact r) - 1 ranges from {min(deviation):+.4f} to {max(deviation):+.4f}")
    for model_name in sorted({e[0] for e in points}):
        sel = [e for e in points if e[0] == model_name]
        top = max(sel, key=lambda e: e[6])
        print(f"  {model_name}: largest speedup {top[6]:.3f} ({top[1]}, budget {top[2]}, {top[3]} tokens, B={top[4]}) at rho = {top[5]:.3f} (ceiling {1 + top[5]:.3f}); largest rho of a workload that fits one chip {max(e[5] for e in sel):.3f}")

    print_section("4. Ceilings (closest approach)")
    for name, st in rep.ceilings.items():
        gs = rep.gain_share[name]
        print(f"  {name}: n = {st.n:,}; max S / ceiling {st.best:.6f} at {st.where}; max (S - 1) / (ceiling - 1) {gs.best:.6f}; smallest S / ceiling {st.smallest:.4f}")
    if rep.sram_max:
        print(f"  largest SRAM-only speedup in the sweep: {rep.sram_max[0]:.5f} at {rep.sram_max[1]}; closed form at that capacity: {rep.sram_max[2]:.5f}")

    for label, info in boundaries.items():
        print_section(f"5. Boundaries, {label}")
        margins = sorted(info["margins"])
        by_model = Counter(m for _, m, _, _ in margins)
        print(f"  k = {info['k']:.3f}; workloads compared: {n_workloads}; cells with a single-chip baseline and a defined rho* (r > k): {dict(by_model)}")
        print(f"  winner differs from the closed-form prediction in {len(info['mismatches'])} cells: {info['mismatches']}")
        informative = [m for m in margins if m[1] == "Llama-3-8B"]
        print(f"  margin |ln(rho / rho*)| over {len(informative)} Llama-3-8B cells, smallest three: " + "; ".join(f"{m[0]:.3f} (B={m[2]}, C={m[3]:,})" for m in informative[:3]))
        print(f"  margin over {sum(1 for m in margins if m[1] != 'Llama-3-8B')} Llama-3-70B cells (rho <= 0.36 < rho*): smallest {min((m[0] for m in margins if m[1] != 'Llama-3-8B'), default=float('nan')):.3f}")
        for model_name, batch, c1, first, c_x in info["first KV context"]:
            if first is None:
                print(f"    {model_name} B={batch}: C1 (BF16) = {c1:,.0f}; KV compression wins no cell for speed")
            else:
                rho_star = ratios(MODELS[model_name], round(c_x), batch).traffic_ratio
                print(f"    {model_name} B={batch}: C1 = {c1:,.0f}; first grid context won by KV for speed = {first:,}; rho there = {rho_star:.2f}, switch at C = {c_x:,.0f} (C / C1 = {c_x / c1:.2f})")

    print_section("6. Independent checks (model side, off the grid)")
    for check in independent:
        print(f"  {'PASS' if check.ok else 'FAIL'}  {check.name}: {check.detail}")

    print_section("7. Energy per token, Llama-3-8B, 128K, BF16, baseline (sweep against closed form, and the floor)")
    for batch, row in sorted(rep.energy_rows.items()):
        m = metrics(LLAMA3_8B, 131072, batch, design_of(row))
        print(f"  B={batch}: sweep {row['energy_per_token_mj']:.1f} mJ, closed form {m.energy_per_token * 1e3:.1f} mJ (feasible {row['feasible']}, n_chips {row['n_chips']})")
    floor = energy_floor(ratios(LLAMA3_8B, 131072, 1))
    print(f"  floor (B -> infinity): {floor.total * 1e3:.1f} mJ = weights {floor.weights * 1e3:.1f} + KV {floor.kv * 1e3:.1f} + compute {floor.compute * 1e3:.1f} + static {floor.static * 1e3:.1f}")
    for batch, chips in ((64, 8),):
        hw = replace(BASELINE, n_chips=chips)
        e = step_energy(evaluate_decode(LLAMA3_8B, 131072, batch, hw), hw).per_token
        print(f"  model at B={batch} on {chips} chips: {e * 1e3:.1f} mJ, {100 * (e / floor.total - 1):.2f}% above the floor (feasible {evaluate_decode(LLAMA3_8B, 131072, batch, hw).feasible})")

    print_section("8. Premise: compute-bound designs")
    total = len(rep.compute_rows)
    single = sum(1 for r in rep.compute_rows if r[7] and r[6] == 1)
    multi = sum(1 for r in rep.compute_rows if r[7] and r[6] > 1)
    cells = Counter((m, c, b) for m, c, b, *_ in rep.compute_rows)
    print(f"  designs with limiter compute: {total:,} in {len(cells)} workloads, batches {sorted({b for _, _, b in cells})}; HBM bandwidths (TB/s) {sorted({r[5] for r in rep.compute_rows})}")
    print(f"  feasible on one chip: {single:,}; feasible on 2 to 8 chips: {multi:,}; feasible on no chip count: {total - single - multi:,}")
    print(f"  I >= R against the limiter: {dict(rep.compute_mismatch)}")
    by_format = Counter(r[3] if r[4] == 0 else f"{r[3]}+Quest" for r in rep.compute_rows)
    print(f"  compute-bound designs by KV format: {dict(by_format)}")

    print_section("9. Improvement per mm2 and per W: closed form against finite differences")
    for key, st in rep.fd.items():
        print(f"  max relative error, {key}: {st.best:.2e} (n = {st.n:,})")
    print(f"  analytic dS/dS_SRAM (dense reads) against the finite difference of adjacent sizes: max relative error {rep.fd_derivative.best:.2e} (n = {rep.fd_derivative.n:,})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit with status 1 if any check fails")
    args = parser.parse_args(argv)
    rep = run_sweep()
    boundaries = {label: boundary_report(rep, generations) for label, generations in BOUNDARY_SETS.items()}
    independent = independent_checks()
    print_report(rep, boundaries, independent)
    failed = [c for c in sweep_checks(rep, boundaries) + independent if not c.ok]
    print_section(f"Checks failed: {len(failed)}")
    for check in failed:
        print(f"  FAIL  {check.name}: {check.detail}")
    return 1 if failed and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
