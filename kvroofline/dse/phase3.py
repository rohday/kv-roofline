"""Three-tier sweep and regime maps of Phase 3 for the reference subset of models (Phase 3 plan, Section 7, items 3-4).

Run from the repository root:

    python -m kvroofline.dse.phase3                                  # reference models, throughput, both ranges
    python -m kvroofline.dse.phase3 --ranking all --jobs 12          # every ranking, 12 processes
    python -m kvroofline.dse.phase3 --models Llama-3-8B --contexts 8192 65536 --batches 1 16
    python -m kvroofline.dse.phase3 --legacy                         # Phase 2 accounting and classes (the check)

Designs (`Phase3Grid`): every KV format and sparse-read budget of the Phase 2 maps; every HBM configuration (HBM3,
HBM3E, HBM4, 1 to 6 stacks); an on-chip tier of each technology of `ON_CHIP_KEYS` and size of `ON_CHIP_MIB` (planar
SRAM also at the baseline's 37.5 MiB), under the uniform placement of Phases 0 to 2 and, where it differs (sparse reads
or windowed layers), the hot-KV placement; and a capacity tier of each technology and size of `CAPACITY_OPTIONS` with
the cold-KV and (MoE models) expert-offload placements, beside the baseline on-chip SRAM. Every tier is built from the
technology table with ECC, the effective bandwidth of step 4 and the KV writes (`kvroofline.memory.three_tier`); the
baseline of every ratio is the baseline chip under the same accounting (five HBM3 stacks, 37.5 MiB of planar SRAM, BF16,
dense reads). Decisions behind the grid: plan, Section 11, item 4.

Intervention classes (`CLASSES3`): KV compression ("kv"), larger planar SRAM under the uniform placement ("sram"), an
on-chip tier of another technology or the hot-KV placement ("onchip"), any HBM configuration other than the baseline's
("hbm") and a capacity tier ("capacity"). A cell's winner is the single class whose best design ranks highest, as in
Phase 2 (`kvroofline.dse.maps`); `phase2_` columns give the winner when only the classes of Phase 2 compete, under the
same accounting, so the two show what the new design classes change.

Area charged against the budget (per chip): an on-chip tier of a new technology is a stacked die charged its full area;
planar SRAM is charged the area above the baseline's 37.5 MiB (Phase 2); each HBM or high-bandwidth-flash site above the
baseline's five costs the PHY and controller area of an HBM stack, and high-bandwidth-flash stacks count against the
stack limit (they take HBM sites on the package); the dequantizer as in Phase 2. Other capacity tiers sit off package
and cost no die area; their static power is charged in the energy. Stacked dies are exempt from the reticle limit (D8).

`--legacy` builds the designs of the Phase 2 maps with the two-tier accounting (`design_from_hardware`, no KV writes)
and the Phase 2 classes; its cells equal those of `kvroofline.dse.phase2` (checked by `kvroofline.dse.verify_phase3`).

Output, in `--out` (default results/phase3): `maps.csv` (one row per cell, the columns of `kvroofline.dse.maps` plus
the tiers and placement of the winning and best combined designs and the Phase 2-class winner) and `summary.csv` (one
row per model, constraint set, chip count and selection). The summary is also printed.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from kvroofline.cost.area import added_area
from kvroofline.cost.energy import MiB, PJ
from kvroofline.cost.hbm import BASELINE_HBM, BASELINE_STACKS, MAX_STACKS, HBMConfig, hbm_configurations
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.dse import maps
from kvroofline.dse.grid import CHIP_COUNTS
from kvroofline.dse.maps import Cell, Constraints, RegimeMap, Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, chip_counts
from kvroofline.dse.select import IN_RANGE, RANKINGS, rank_key
from kvroofline.evidence.compression_range import published_range_label_for_model
from kvroofline.memory import three_tier as tt
from kvroofline.memory.efficiency import EfficiencyCase, case_fields
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.analytical_decode import EXPERTS_ACTIVE, KV_WINDOW, RECURRENT_STATE, WEIGHTS, decode_step
from kvroofline.workload.kv_formats import BF16, FP8, INT2_KIVI, INT4, INT8
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.model_zoo import ZOO
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding

# Reference subset (plan, Section 7 item 3; Section 11 item 3)
REFERENCE = ("Llama-3-8B", "Llama-3-70B", "Qwen3-30B-A3B", "DeepSeek-V3", "Qwen3-Next-80B-A3B")

ON_CHIP_KEYS = ("sram", "sram-3d", "edram-si", "edram-os", "stt-mram", "sot-mram")
ON_CHIP_MIB = (64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0)
# Capacity tiers per chip: (technology, units). Two sizes each, about 0.1-0.5 TB and 0.5-2 TB per chip (high-bandwidth
# flash: one or two stacks; NAND SSD: one or four drives); plan, Section 11, item 4.
CAPACITY_OPTIONS = (("lpddr5x", 8), ("lpddr5x", 32), ("cxl-ddr5", 4), ("cxl-ddr5", 8), ("hbf", 1), ("hbf", 2), ("ssd", 1), ("ssd", 4))
ON_PACKAGE = frozenset({"hbf"})  # capacity tiers that take HBM sites (count against the stack limit, charged PHY area)

CLASSES3 = ("kv", "sram", "onchip", "hbm", "capacity")
PHASE2_CLASSES = ("kv", "sram", "hbm")
BIT = {c: 1 << i for i, c in enumerate(CLASSES3)}

# Labels for the new classes and limits in the map tables (the Phase 2 entries are unchanged)
maps.CLASS_LABELS.setdefault("onchip", "T0")
maps.CLASS_LABELS.setdefault("capacity", "T2")
maps.LIMITER_NAMES.setdefault("onchip", "on-chip tier")
maps.LIMITER_NAMES.setdefault("capacity", "capacity tier")
maps.LIMIT_ABBREVIATIONS.setdefault("on-chip tier", "T0")
maps.LIMIT_ABBREVIATIONS.setdefault("capacity tier", "T2")


@dataclass(frozen=True)
class Phase3Grid:
    """Workloads and designs of the Phase 3 maps (module docstring; plan, Section 11, item 4)."""

    models: tuple[ModelConfig, ...] = tuple(ZOO[n] for n in REFERENCE)
    contexts: tuple[int, ...] = tuple(2048 * 2**k for k in range(8))  # 2K to 256K, as the Phase 2 maps
    batches: tuple[int, ...] = (1, 4, 16, 64, 256)
    kv_formats: tuple = (BF16, FP8, INT8, INT4, INT2_KIVI)
    sparsity_budgets: tuple[int | None, ...] = (None, 1024, 2048, 4096)
    hbm_configs: tuple[HBMConfig, ...] = hbm_configurations()
    on_chip_keys: tuple[str, ...] = ON_CHIP_KEYS
    on_chip_mib: tuple[float, ...] = ON_CHIP_MIB
    capacity: tuple[tuple[str, int], ...] = CAPACITY_OPTIONS
    hot_kv: bool = True  # also evaluate the hot-KV placement where it differs from the uniform one
    # Workload settings held fixed in one sweep
    bytes_per_weight: float = 2.0
    speculative: SpeculativeDecoding | None = None
    evidence_transfer: bool = True
    efficiency: EfficiencyCase | None = None  # eta per traffic class of every design (`kvroofline.memory.efficiency`); None: eta = 1
    output_tokens: int = 1024  # sets the KV lifetime (refresh of gain cells); 256 to 16K in the sensitivity cases
    page_tokens: int | None = 16  # paged KV with 16-token blocks; None reads a layer's whole cache (sensitivity)
    # Technology settings (sensitivity cases): corner per technology key ("low" / "high"), ECC, row locality
    corners: tuple[tuple[str, str], ...] = ()
    ecc: bool = True
    row_locality: bool = True
    bound: str = "serial"  # "serial" (the model's convention) or "prefetch" (tier 2 concurrent; plan, Section 11, item 1)
    attention: object = None  # attention model for the hot-KV placement (sensitivity case; uniform models only)
    params: CostParams = NOMINAL
    # Phase 2 accounting and designs (the check that the driver reproduces the Phase 2 maps)
    legacy: bool = False
    legacy_sram_mib: tuple[float, ...] = (32, 37.5, 64, 128, 256, 512, 1024)

    def __post_init__(self):
        if self.bound not in ("serial", "prefetch"):
            raise ValueError(f"bound must be 'serial' or 'prefetch'; got {self.bound!r}")

    def corner(self, key: str) -> str:
        return dict(self.corners).get(key, "nominal")

    @property
    def classes(self) -> tuple[str, ...]:
        return PHASE2_CLASSES if self.legacy else CLASSES3


# Tiers


def _main(grid: Phase3Grid, hbm: HBMConfig) -> tt.Tier:
    t = tt.main_tier(hbm, ecc=grid.ecc, corner=grid.corner(hbm.generation.name.lower()))
    return t if grid.row_locality else replace(t, row_miss_k0=0.0)


def _on_chip(grid: Phase3Grid, key: str, mib: float) -> tt.Tier:
    return tt.on_chip_tier(key, capacity=mib * MiB, ecc=grid.ecc, corner=grid.corner(key), params=grid.params)


def _capacity(grid: Phase3Grid, key: str, units: int) -> tt.Tier:
    t = tt.capacity_tier(key, units, ecc=grid.ecc, corner=grid.corner(key))
    return t if grid.row_locality else replace(t, row_miss_k0=0.0)


@dataclass(frozen=True)
class _Option:
    """One design of a workload apart from the KV format and sparse reads."""

    placement: str
    on_chip_key: str
    on_chip_mib: float
    on_chip: tt.Tier | None
    hbm: HBMConfig
    main: tt.Tier
    capacity_key: str | None = None
    capacity_units: int = 0
    capacity: tt.Tier | None = None
    legacy_hw: object = None  # legacy: the HardwareConfig of the design


def _options(grid: Phase3Grid, n_chips: int, peak: float) -> tuple[list[_Option], list[_Option]]:
    """(designs without a capacity tier, designs with one), in the order of the Phase 2 sweep for the former."""
    if grid.legacy:
        out = []
        for mib in grid.legacy_sram_mib:
            for hbm in grid.hbm_configs:
                hw = replace(BASELINE, name="sweep", peak_flops=peak, sram_capacity=mib * MiB, sram_bandwidth=BASELINE.sram_bandwidth,
                             hbm_bandwidth=hbm.bandwidth, n_chips=n_chips, **case_fields(grid.efficiency))
                d = tt.design_from_hardware(hw, grid.params, hbm)
                out.append(_Option(tt.BASELINE, "sram", mib, d.on_chip, hbm, d.main, legacy_hw=hw))
        return out, []
    mains = {h: _main(grid, h) for h in grid.hbm_configs}
    sizes = [("sram", BASELINE.sram_capacity / MiB)] + [(k, m) for k in grid.on_chip_keys for m in grid.on_chip_mib]
    plain = []
    for key, mib in sizes:
        t0 = _on_chip(grid, key, mib)
        for pl in (tt.BASELINE, tt.HOT_KV) if grid.hot_kv else (tt.BASELINE,):
            for h in grid.hbm_configs:
                plain.append(_Option(pl, key, mib, t0, h, mains[h]))
    base0 = _on_chip(grid, "sram", BASELINE.sram_capacity / MiB)
    offload = []
    for key, units in grid.capacity:
        t2 = _capacity(grid, key, units)
        for pl in (tt.COLD_KV, tt.EXPERT_OFFLOAD):
            for h in grid.hbm_configs:
                if key in ON_PACKAGE and h.stacks + units > MAX_STACKS:
                    continue  # more sites than any stack limit allows
                offload.append(_Option(pl, "sram", BASELINE.sram_capacity / MiB, base0, h, mains[h], key, units, t2))
    return plain, offload


# Rows


def _limiter(r: tt.ThreeTierResult, legacy: bool) -> str:
    """'compute' or the tier with the largest time; ties go to the main tier, then the on-chip tier (as Phase 2)."""
    if r._uniform:
        c, times = r.t_compute, [u.time for u in r.tiers]
    else:
        c, times = r.t_compute_scaled, list(r.tier_times)
    if c >= sum(times):
        return "compute"
    i = max((1, 0, 2), key=lambda k: times[k])
    return {0: "sram" if legacy else "onchip", 1: "hbm", 2: "capacity"}[i]


def _energy_terms(r: tt.ThreeTierResult, e: tt.ThreeTierEnergy, d: tt.Design) -> dict[str, float]:
    """Energy of the step (J) grouped as in Phase 2: weights (weights and active experts), kv (KV, recurrent state and
    dequantization), compute, static."""
    weights = kv = 0.0
    for ld in r.loads:
        tier = d.tier(ld.tier)
        j = (tier.bytes_moved(ld.read, ld.granularity) * tier.read_pj_per_bit
             + tier.bytes_moved(ld.written, ld.granularity) * tier.write_pj_per_bit) * 8 * PJ
        if ld.data_class in (WEIGHTS, EXPERTS_ACTIVE):
            weights += j
        else:
            kv += j
    return {"weights": weights, "kv": kv + e.dequant, "compute": e.compute, "static": sum(e.static)}


def _interventions(fmt, budget, opt: _Option, legacy: bool) -> tuple[str, bool]:
    used = []
    if fmt.name != BF16.name or budget is not None:
        used.append("kv")
    base_mib = BASELINE.sram_capacity / MiB
    if opt.on_chip_key == "sram" and opt.placement != tt.HOT_KV:
        if opt.on_chip_mib > base_mib:
            used.append("sram")
    else:
        used.append("onchip")
    if opt.hbm != BASELINE_HBM:
        used.append("hbm")
    if opt.capacity is not None:
        used.append("capacity")
    downgrade = (opt.on_chip_key == "sram" and opt.on_chip_mib < base_mib) or opt.hbm.bandwidth < BASELINE.hbm_bandwidth
    return "+".join(used) or "none", downgrade


def _area(fmt, opt: _Option, grid: Phase3Grid) -> tuple[float, float, bool]:
    """(added mm², charged mm², fits the reticle) per chip; see the module docstring."""
    params = grid.params
    if opt.legacy_hw is not None:
        a = added_area(opt.legacy_hw, fmt, params, BASELINE, opt.hbm)
        return a.added_mm2, a.charged_mm2, a.fits_reticle
    if opt.on_chip_key == "sram":
        on_chip = opt.on_chip.area_mm2 - _on_chip(grid, "sram", BASELINE.sram_capacity / MiB).area_mm2
    else:
        on_chip = opt.on_chip.area_mm2
    sites = opt.hbm.stacks + (opt.capacity_units if opt.capacity_key in ON_PACKAGE else 0)
    site_mm2 = (sites - BASELINE_STACKS) * params.hbm_stack_area_mm2
    dequant = params.dequant_area_mm2 if fmt.is_quantized else 0.0
    fits = params.base_die_mm2 + site_mm2 + dequant <= params.reticle_mm2
    return on_chip + site_mm2 + dequant, max(0.0, on_chip) + max(0.0, site_mm2) + dequant, fits


def _row(model, context, batch, fmt, budget, label, opt: _Option, r: tt.ThreeTierResult, d: tt.Design, grid: Phase3Grid) -> dict:
    e = tt.three_tier_energy(r, d, grid.params)
    terms = _energy_terms(r, e, d)
    t = r.t_summed
    if grid.bound == "prefetch":
        t = r.t_prefetch
        terms["static"] *= t / r.t_summed  # static power over the shorter step
    total = sum(terms.values())
    tokens = r.step.tokens
    added, charged, fits = _area(fmt, opt, grid)
    interventions, downgrade = _interventions(fmt, budget, opt, grid.legacy)
    return {
        "model": model.name,
        "context": context,
        "batch": batch,
        "kv_format": fmt.name,
        "sparsity_budget": budget or 0,
        "published_range": label,
        "placement": opt.placement,
        "on_chip": opt.on_chip_key,
        "sram_mib": opt.on_chip_mib,
        "hbm_bw_tbs": opt.hbm.bandwidth / 1e12,
        "hbm_generation": opt.hbm.generation.name,
        "hbm_stacks": opt.hbm.stacks,
        "capacity_tier": opt.capacity_key or "",
        "capacity_units": opt.capacity_units,
        "stacks_used": opt.hbm.stacks + (opt.capacity_units if opt.capacity_key in ON_PACKAGE else 0),
        "interventions": interventions,
        "downgrade": downgrade,
        "feasible": r.feasible and fits,
        "kv_offloaded_share": r.kv_offloaded_share,
        "experts_resident": r.experts_resident,
        "limiter": _limiter(r, grid.legacy),
        "t_summed_ms": t * 1e3,
        "t_serial_ms": r.t_summed * 1e3,
        "t_prefetch_ms": r.t_prefetch * 1e3,
        "t0_ms": r.tiers[0].time * 1e3,
        "t1_ms": r.tiers[1].time * 1e3,
        "t2_ms": r.tiers[2].time * 1e3,
        "throughput": tokens / t,
        "energy_per_token_mj": total / tokens * 1e3,
        **{f"e_{k}_mj": v / tokens * 1e3 for k, v in terms.items()},
        "energy_dominant": max(terms, key=terms.get),
        "power_w": total / t,
        "added_area_mm2": added,
        "area_charged_mm2": charged,
        "peak_tflops": d.peak_flops / 1e12,
        "n_chips": d.n_chips,
    }


def _hot_differs(step, model: ModelConfig) -> bool:
    """The hot-KV placement differs from the uniform one only with sparse reads or windowed layers."""
    return step.sparsity is not None or any(c.name == KV_WINDOW for c in step.data_classes)


def _efficiency(grid: Phase3Grid, n_chips: int) -> dict:
    """The efficiency fields and chip count of the grid's designs: the baseline's efficiency unless the grid sets a case."""
    return {"efficiency": BASELINE.efficiency, "n_chips": n_chips, **case_fields(grid.efficiency)}


def sweep_workload3(model: ModelConfig, context: int, batch: int, grid: Phase3Grid, n_chips: int = 1,
                    peak_flops: float = BASELINE.peak_flops) -> list[dict]:
    """Every design of one workload, one row per design (Phase 2 order for the designs without a capacity tier).

    Designs with a capacity tier are evaluated only for steps that do not fit in the main tier: otherwise nothing is
    offloaded and the design equals one without it, at more energy.
    """
    plain, offload = _options(grid, n_chips, peak_flops)
    rows = []
    for fmt in grid.kv_formats:
        for budget in grid.sparsity_budgets:
            sp = None if budget is None else QuestSparsity(token_budget=budget)
            step = decode_step(model, context, batch, fmt, sp, grid.bytes_per_weight, grid.speculative,
                               None if grid.legacy else grid.output_tokens, None if grid.legacy else grid.page_tokens)
            label = published_range_label_for_model(fmt, sp, context, model.name, transfer=grid.evidence_transfer)
            hot = _hot_differs(step, model)
            for opt in plain:
                if opt.placement == tt.HOT_KV and not hot:
                    continue
                d = tt.Design("d", opt.main, peak_flops, opt.on_chip, None, **_efficiency(grid, n_chips))
                r = tt.evaluate_three_tier(step, d, opt.placement, moe=model.moe,
                                           attention=grid.attention if opt.placement == tt.HOT_KV else None,
                                           writes=not grid.legacy)
                rows.append(_row(model, context, batch, fmt, budget, label, opt, r, d, grid))
            if not offload or step.weight_capacity_bytes + step.state_footprint_bytes + step.kv_footprint_bytes <= offload[0].main.capacity * n_chips:
                continue
            for opt in offload:
                if opt.placement == tt.EXPERT_OFFLOAD and model.moe is None:
                    continue
                d = tt.Design("d", opt.main, peak_flops, opt.on_chip, opt.capacity, **_efficiency(grid, n_chips))
                r = tt.evaluate_three_tier(step, d, opt.placement, moe=model.moe, writes=True)
                if r.tiers[2].stored_bytes == 0:
                    continue  # nothing offloaded
                rows.append(_row(model, context, batch, fmt, budget, label, opt, r, d, grid))
    return rows


def baseline_row(model: ModelConfig, context: int, batch: int, grid: Phase3Grid, n_chips: int = 1,
                 peak_flops: float = BASELINE.peak_flops) -> dict:
    """The baseline design (five HBM3 stacks, 37.5 MiB planar SRAM, BF16, dense reads) under the grid's accounting."""
    g = replace(grid, kv_formats=(BF16,), sparsity_budgets=(None,), hbm_configs=(BASELINE_HBM,), on_chip_keys=(),
                capacity=(), hot_kv=False, legacy_sram_mib=(BASELINE.sram_capacity / MiB,))
    rows = sweep_workload3(model, context, batch, g, n_chips, peak_flops)
    return rows[0]


# Selection (the rules of kvroofline.dse.select.winning_class over the rows of one workload, without re-scanning them)


class _Table:
    """The rows of one workload, sorted once per ranking by `rank_key` (first row first on a tie, as Python's max), so
    that a selection scans them only until it has found the best row of every class."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        base_bw = BASELINE.hbm_bandwidth / 1e12
        self.facts = [
            (
                r["feasible"],
                r["downgrade"],
                r["hbm_bw_tbs"] < base_bw,
                r["area_charged_mm2"],
                r["published_range"] in IN_RANGE,
                r["hbm_generation"],
                r["stacks_used"],
                r["power_w"] / r["n_chips"],
                1e3 / r["t_summed_ms"],
                0 if r["interventions"] == "none" else sum(BIT[c] for c in r["interventions"].split("+")),
            )
            for r in rows
        ]
        self.order = {}
        for ranking in RANKINGS:
            keys = [rank_key(r, ranking) for r in rows]
            self.order[ranking] = sorted(range(len(rows)), key=lambda i: (keys[i], -i), reverse=True)


class _Workload3(maps._Workload):
    """The designs of one workload and the selection among them, with the cell logic of `kvroofline.dse.maps`."""

    def __init__(self, model, context, batch, c: Constraints, grid: Phase3Grid, classes: tuple[str, ...], table: _Table, base: dict):
        self.model, self.context, self.batch = model, context, batch
        self.grid, self.classes, self.t, self._baseline = grid, classes, table, base
        self.allowed = sum(BIT[k] for k in classes)

    def fits(self) -> bool:
        return any(f[0] and not f[9] & ~self.allowed for f in self.t.facts)

    def baseline(self) -> dict:
        return self._baseline

    def pick(self, c: Constraints, s: Selection):
        """As `kvroofline.dse.maps._Workload.pick`: (winning class, its design, best combined design) or None."""
        t, allowed = self.t, self.allowed
        gens, stacks, budget = set(c.hbm_generations), c.max_stacks, c.area_budget_mm2
        below_ok = c.admits_below_baseline
        cap, target, in_range = c.power_cap_w, s.speed_target, s.published_range
        wanted = {BIT[k]: k for k in self.classes}
        best: dict[str, dict] = {}
        combined = None
        for i in t.order[s.ranking]:
            feasible, down, below, area, inr, gen, used, power, speed, mask = t.facts[i]
            if mask & ~allowed or not feasible or area > budget or gen not in gens or used > stacks:
                continue
            if down and not (below and below_ok):  # SRAM-only downgrades never compete; HBM ones only if admitted
                continue
            if (in_range and not inr) or (cap is not None and power > cap) or (target is not None and speed < target):
                continue
            row = t.rows[i]
            if combined is None:
                combined = row
            if mask == 0:
                for k in self.classes:
                    best.setdefault(k, row)
            elif mask in wanted:
                best.setdefault(wanted[mask], row)
            if len(best) == len(self.classes):
                break
        if not best:
            return None if combined is None else ("combined", combined, combined)
        winner = max((k for k in self.classes if k in best), key=lambda k: rank_key(best[k], s.ranking))
        design = best[winner]
        return ("baseline" if design["interventions"] == "none" else winner), design, combined


# Maps of one workload (run in worker processes)


@dataclass(frozen=True)
class _Job:
    model: str
    n_chips: int
    context: int
    batch: int
    grid: Phase3Grid
    sets: tuple[tuple[str, tuple[str, ...]], ...]
    selections: tuple[Selection, ...]
    peak_flops: float = BASELINE.peak_flops
    model_override: ModelConfig | None = None


def _run_job(job: _Job) -> list[tuple[str, int, Selection, str, Cell]]:
    """Cells of one workload: (constraint set, chip count, selection, class set, cell)."""
    model = job.model_override or ZOO[job.model]
    rows = sweep_workload3(model, job.context, job.batch, job.grid, job.n_chips, job.peak_flops)
    base = baseline_row(model, job.context, job.batch, job.grid, job.n_chips, job.peak_flops)
    table = _Table(rows)
    out = []
    class_sets = {"all": job.grid.classes}
    if not job.grid.legacy:
        class_sets["phase2"] = PHASE2_CLASSES
    for set_name, generations in job.sets:
        c = Constraints(hbm_generations=generations, n_chips=job.n_chips, peak_flops=job.peak_flops)
        for label, classes in class_sets.items():
            w = _Workload3(model, job.context, job.batch, c, job.grid, classes, table, base)
            for s in job.selections:
                out.append((set_name, job.n_chips, s, label, w.cell(c, s)))
    return out


@dataclass
class ModelMaps:
    """Maps of one model: (constraint set, chip count, class set) -> selection -> map."""

    model: str
    maps: dict = field(default_factory=dict)


def run_maps(
    models: tuple[str, ...] = REFERENCE,
    selections: tuple[Selection, ...] = (Selection(), Selection(published_range=True)),
    grid: Phase3Grid = Phase3Grid(),
    sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS,
    jobs: int = 1,
    log=print,
    transform=None,
) -> dict[str, ModelMaps]:
    """Regime maps of `models` on the grid's workloads, on one chip and on the smallest chip count that holds the
    weights (Phase 2 rule). `transform` (model -> model) changes each model first (routing skew)."""
    work = []
    for name in models:
        model = ZOO[name] if transform is None else transform(ZOO[name])
        for n in chip_counts(model, grid.bytes_per_weight):
            for context in grid.contexts:
                for batch in grid.batches:
                    work.append(_Job(name, n, context, batch, replace(grid, models=()), tuple(sets.items()), selections,
                                     model_override=None if transform is None else model))
    results = []
    start = time.perf_counter()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            for k, res in enumerate(ex.map(_run_job, work, chunksize=1)):
                results.append((work[k], res))
                if (k + 1) % 20 == 0:
                    log(f"  {k + 1}/{len(work)} workloads, {time.perf_counter() - start:.0f} s")
    else:
        for k, job in enumerate(work):
            results.append((job, _run_job(job)))
    out: dict[str, ModelMaps] = {}
    for job, res in results:
        mm = out.setdefault(job.model, ModelMaps(job.model))
        for set_name, n, s, label, cell in res:
            mm.maps.setdefault((set_name, n, label), {}).setdefault(s, {})[(job.model, job.context, job.batch)] = cell
    bandwidths = tuple(sorted({h.bandwidth / 1e12 for h in grid.hbm_configs}))
    for mm in out.values():
        for (set_name, n, label), by_sel in mm.maps.items():
            c = Constraints(hbm_generations=sets[set_name], n_chips=n)
            for s, cells in by_sel.items():
                by_sel[s] = RegimeMap(c, s, (mm.model,), grid.contexts, grid.batches, cells, bandwidths)
    return out


# Output


def design_columns(d: dict | None, prefix: str) -> dict:
    keys = ("placement", "on_chip", "capacity_tier", "capacity_units", "kv_offloaded_share", "experts_resident", "t_prefetch_ms", "t_serial_ms")
    return {prefix + k: (None if d is None else d[k]) for k in keys}


def map_rows(m: RegimeMap, set_name: str, phase2: RegimeMap | None = None) -> list[dict]:
    out = []
    for row, cell in zip(m.rows(), m.cells.values()):
        row = {"constraint_set": set_name, **row, **design_columns(cell.design, ""), **design_columns(cell.combined, "combined_")}
        if phase2 is not None:
            p = phase2.cells[(cell.model, cell.context, cell.batch)]
            row.update({"phase2_winner_class": p.winner, "phase2_reason": p.reason, "phase2_speedup": p.ratio(p.design, "throughput"),
                        "phase2_ratio": p.ratio(p.design), "phase2_combined_ratio": p.ratio(p.combined),
                        "phase2_interventions": None if p.design is None else p.design["interventions"]})
        out.append(row)
    return out


def summary_row(model: str, set_name: str, m: RegimeMap, phase2: RegimeMap | None = None) -> dict:
    """Counts and median gains of one map, and what the new classes change against the Phase 2 classes."""
    cells = list(m.cells.values())
    designed = [c for c in cells if c.design is not None]
    contested = [c for c in designed if not c.needed_to_fit]
    median = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    uses = lambda c, k: k in c.design["interventions"].split("+")  # noqa: E731
    row = {
        "model": model,
        "constraint_set": set_name,
        "n_chips": m.constraints.n_chips,
        "ranking": m.selection.ranking,
        "published_range_only": m.selection.published_range,
        "workloads": len(cells),
        "does_not_fit": sum(1 for c in cells if c.reason == "does not fit"),
        "none_within_range": sum(1 for c in cells if c.reason == "none within range"),
        "fit_needs_design": sum(1 for c in designed if c.needed_to_fit),
        "fit_by_capacity_tier": sum(1 for c in designed if c.needed_to_fit and uses(c, "capacity")),
        # cells that need a design to fit whose best design over all classes has a capacity tier, with its speed
        "fit_best_uses_capacity": len(t2 := [1e3 / c.combined["t_summed_ms"] for c in designed
                                              if c.needed_to_fit and uses_k(c.combined, "capacity")]),
        **{f"won_{k}": sum(1 for c in contested if c.winner == k) for k in CLASSES3},
        "won_combined_or_baseline": sum(1 for c in contested if c.winner in ("combined", "baseline")),
        "best_uses_onchip": sum(1 for c in contested if c.combined is not None and uses_k(c.combined, "onchip")),
        "best_uses_capacity": sum(1 for c in designed if c.combined is not None and uses_k(c.combined, "capacity")),
        "median_winner_ratio": median([c.ratio(c.design) for c in contested]),
        "median_combined_ratio": median([c.ratio(c.combined) for c in contested]),
        "fit_best_capacity_median_tok_s": median(t2),
        "fit_best_capacity_max_tok_s": max(t2) if t2 else None,
    }
    if phase2 is not None:
        pairs = [(c, phase2.cells[k]) for k, c in m.cells.items()]
        row["winner_changed"] = sum(1 for c, p in pairs if c.winner != p.winner)
        row["newly_fit"] = sum(1 for c, p in pairs if c.design is not None and p.reason == "does not fit")
        # gain of the best design over all classes against the best with the Phase 2 classes (> 1 is better)
        flip = m.selection.ranking != "throughput"  # energy and EDP ratios: lower is better
        gains = [(p.ratio(p.combined) / c.ratio(c.combined)) if flip else (c.ratio(c.combined) / p.ratio(p.combined))
                 for c, p in pairs if c.combined is not None and p.combined is not None and not c.needed_to_fit]
        row["median_gain_over_phase2_classes"] = median(gains)
        row["max_gain_over_phase2_classes"] = max(gains) if gains else None
    return row


def uses_k(d: dict, k: str) -> bool:
    return k in d["interventions"].split("+")


def write(out_dir: Path, results: dict[str, ModelMaps]) -> tuple[list[dict], int]:
    """Write maps.csv, summary.csv and tables.md (every map as a table); returns the summary rows and the cell count."""
    summary, cells, tables = [], [], []
    for name, mm in results.items():
        for (set_name, n, label), by_sel in mm.maps.items():
            if label != "all":
                continue
            p2 = mm.maps.get((set_name, n, "phase2"), {})
            for s, m in by_sel.items():
                summary.append(summary_row(name, set_name, m, p2.get(s)))
                cells += map_rows(m, set_name, p2.get(s))
                tables += [f"## {name}; {set_name}; {maps.describe(m)}", "", m.table(), ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((out_dir / "summary.csv", summary), (out_dir / "maps.csv", cells)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out_dir / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    return summary, len(cells)


def _format(r: dict) -> str:
    ratio = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    scope = "range" if r["published_range_only"] else "any"
    text = (f"{r['model']:20s} {r['constraint_set']:12s} {r['n_chips']} chip {r['ranking']:10s} {scope:5s} | "
            + " ".join(f"{maps.CLASS_LABELS.get(k, k)} {r['won_' + k]:2d}" for k in CLASSES3)
            + f" other {r['won_combined_or_baseline']:2d} | fit {r['fit_needs_design']:2d} (T2 {r['fit_best_uses_capacity']:2d}) "
            f"no-fit {r['does_not_fit']:2d} | median {ratio(r['median_winner_ratio'])} combined {ratio(r['median_combined_ratio'])}")
    if "winner_changed" in r:
        text += f" | vs Phase 2 classes: changed {r['winner_changed']:2d}, newly fit {r['newly_fit']:2d}, gain {ratio(r['median_gain_over_phase2_classes'])}"
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(REFERENCE), choices=sorted(ZOO), metavar="MODEL", help="models (default: the reference subset)")
    parser.add_argument("--contexts", nargs="+", type=int, help="contexts (default: 2K to 256K)")
    parser.add_argument("--batches", nargs="+", type=int, help="batch sizes (default: 1 4 16 64 256)")
    parser.add_argument("--ranking", choices=(*RANKINGS, "all"), default="throughput", help="ranking (default: throughput)")
    parser.add_argument("--bound", choices=("serial", "prefetch"), default="serial", help="step-time bound (default: serial)")
    parser.add_argument("--legacy", action="store_true", help="Phase 2 accounting, designs and classes (the check)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default: 1)")
    parser.add_argument("--out", type=Path, default=Path("results/phase3"), help="output directory (default: results/phase3)")
    args = parser.parse_args(argv)
    grid = Phase3Grid(bound=args.bound, legacy=args.legacy)
    if args.contexts:
        grid = replace(grid, contexts=tuple(args.contexts))
    if args.batches:
        grid = replace(grid, batches=tuple(args.batches))
    rankings = RANKINGS if args.ranking == "all" else (args.ranking,)
    selections = tuple(Selection(r, p) for r in rankings for p in (False, True))
    start = time.perf_counter()
    results = run_maps(tuple(args.models), selections, grid, jobs=args.jobs)
    summary, n = write(args.out, results)
    for r in summary:
        print(_format(r))
    print(f"\nWrote {len(summary)} summary rows and {n} cells to {args.out} in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
