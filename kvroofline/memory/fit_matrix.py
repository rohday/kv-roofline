"""Fit matrix of Phase 3 (plan, Section 7, item 2): data class × technology, pass or fail on each measure, with the margin.

Per class, the requirement is the most demanding one over the reference models and operating points of
`kvroofline.memory.requirements_report`, per chip: system requirements divided by the smallest chip count that holds
the model's BF16 weights (the rule of the Phase 2 and 3 maps). Each technology is one tier per chip, built with the tier
builders of the three-tier model (ECC included), in the largest configuration the Phase 3 maps use:

- on-chip technologies: 100 mm² of die (the area budget of the maps), at the technology's per-die bandwidth;
- HBM generations: six stacks (the die-edge limit), 192 GB per chip as in the model;
- capacity technologies: the larger size of the maps (32 LPDDR5X packages, 8 CXL expanders, 2 high-bandwidth-flash
  stacks, 4 SSDs); PCM (reference only) one DIMM. ReRAM has no bandwidth or capacity values and is left out of those
  measures.

Measures (margin = what the tier provides over what the class needs; fails below 1):

- read and write bandwidth: the class served from this tier alone at the speed target;
- capacity: the class's footprint per chip;
- granularity: the share of the tier's peak that reads of the class's access size reach (effective bandwidth of step
  4, with 16-token pages for dense KV reads); fails below 90 % (plan, Section 5.4);
- endurance and retention: `kvroofline.memory.requirements.fit`;
- error rate: the raw bit-error rate against the tolerated range (10⁻¹⁵ to 10⁻⁶ per bit after ECC). Below the range it
  passes without ECC; inside it, it depends on the tolerance that Phase 4 measures; above it (NAND flash, 10⁻³), it
  passes only through the technology's own ECC (the flash controller's code, which the product's data figures already
  include). A technology without a raw rate in the table (SRAM, DRAM, gain cells) is taken as passing with its standard
  ECC. The rate after ECC is not modelled (plan, Section 10).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvroofline.cost.hbm import HBM_GENERATIONS, MAX_STACKS, HBMConfig
from kvroofline.memory import three_tier as tt
from kvroofline.memory.requirements import TOLERATED_BER, ClassRequirement, fit, requirements
from kvroofline.memory.technologies import TECHNOLOGIES, Technology
from kvroofline.workload import BF16, decode_step
from kvroofline.workload.model_zoo import ZOO

ON_CHIP_AREA_MM2 = 100.0
CAPACITY_UNITS = {"lpddr5x": 32, "cxl-ddr5": 8, "hbf": 2, "ssd": 4, "pcm": 1}
MAIN_CAPACITY = 192e9
CHIP_COUNTS = (1, 2, 4, 8)
PAGE_TOKENS = 16
GRANULARITY_SHARE = 0.9

READ, WRITE, CAPACITY, GRANULARITY, ENDURANCE, RETENTION, ERRORS = (
    "read bandwidth", "write bandwidth", "capacity", "granularity", "endurance", "retention", "error rate")
MEASURES = (READ, WRITE, CAPACITY, GRANULARITY, ENDURANCE, RETENTION, ERRORS)


def weight_chips(model: str) -> int:
    """Smallest chip count whose main memory (192 GB per chip) holds the model's BF16 weights."""
    w = ZOO[model].weight_bytes(2.0)
    return next((n for n in CHIP_COUNTS if w <= n * MAIN_CAPACITY), CHIP_COUNTS[-1])


def tier(tech: Technology) -> tuple[tt.Tier | None, str]:
    """The tier of `tech` per chip, and its configuration; None if the technology has no bandwidth values."""
    if tech.tier == "on-chip":
        return tt.on_chip_tier(tech.key, area_mm2=ON_CHIP_AREA_MM2), f"{ON_CHIP_AREA_MM2:g} mm²"
    if tech.tier == "main":
        gen = next(g for g in HBM_GENERATIONS if g.name.lower() == tech.key)
        return tt.main_tier(HBMConfig(gen, MAX_STACKS), MAIN_CAPACITY), f"{MAX_STACKS} stacks"
    if tech.read_bandwidth_gb_s is None:
        return None, "—"
    units = CAPACITY_UNITS[tech.key]
    return tt.capacity_tier(tech.key, units), f"{units} {tech.unit.split(' ')[0]}{'s' if units > 1 else ''}"


@dataclass(frozen=True)
class Worst:
    """Most demanding per-chip requirement of one class on each measure, over models and operating points."""

    name: str
    read: float
    write: float
    capacity: float
    granularity: float | None  # smallest access size
    endurance_req: ClassRequirement  # most writes per cell, then longest retention
    retention_req: ClassRequirement  # longest retention


def worst_per_chip(models, points, speed: float, output: int, years: float) -> dict[str, Worst]:
    acc: dict[str, dict] = {}
    for model in models:
        n = weight_chips(model)
        for context, batch in points:
            step = decode_step(ZOO[model], context, batch, BF16, output_tokens=output, page_tokens=PAGE_TOKENS)
            for r in requirements(step, speed, years):
                a = acc.setdefault(r.name, {"read": 0.0, "write": 0.0, "capacity": 0.0, "granularity": None, "end": r, "ret": r})
                a["read"] = max(a["read"], r.read_bandwidth / n)
                a["write"] = max(a["write"], r.write_bandwidth / n)
                a["capacity"] = max(a["capacity"], r.capacity_bytes / n)
                if r.granularity_bytes:
                    a["granularity"] = r.granularity_bytes if a["granularity"] is None else min(a["granularity"], r.granularity_bytes)
                if (r.writes_per_cell, r.retention_s or 0.0) > (a["end"].writes_per_cell, a["end"].retention_s or 0.0):
                    a["end"] = r
                if (r.retention_s or 0.0) > (a["ret"].retention_s or 0.0):
                    a["ret"] = r
    return {k: Worst(k, a["read"], a["write"], a["capacity"], a["granularity"], a["end"], a["ret"]) for k, a in acc.items()}


@dataclass(frozen=True)
class Cell:
    """Outcome of one technology for one class on one measure."""

    passed: bool | None  # None: not determined (no value, or the error tolerance of Phase 4)
    margin: float | None
    text: str


def _ratio(have: float, need: float) -> float:
    return math.inf if need == 0 else have / need


def evaluate(tech: Technology, w: Worst, years: float) -> dict[str, Cell]:
    t, _ = tier(tech)
    out: dict[str, Cell] = {}
    if t is None:
        for m in (READ, WRITE, CAPACITY, GRANULARITY):
            out[m] = Cell(None, None, "no value")
    else:
        for m, have, need in ((READ, t.read_bandwidth, w.read), (WRITE, t.write_bandwidth, w.write), (CAPACITY, t.capacity, w.capacity)):
            r = _ratio(have, need)
            out[m] = Cell(r >= 1, r, "")
        share = t.effective_bandwidth(t.read_bandwidth, w.granularity) / t.read_bandwidth if w.granularity else 1.0
        out[GRANULARITY] = Cell(share >= GRANULARITY_SHARE, share, "")
    f = fit(tech, w.endurance_req, years)
    out[ENDURANCE] = Cell(f.endurance_margin >= 1, f.endurance_margin, "")
    g = fit(tech, w.retention_req, years)
    out[RETENTION] = Cell(True, g.retention_margin, g.retention)  # refresh and rewrite pass at a cost (endurance, energy)
    ber = tech.bit_error_rate.nominal if tech.bit_error_rate is not None else None
    if ber is None or ber <= TOLERATED_BER[0]:
        out[ERRORS] = Cell(True, None, "standard ECC" if ber is None else "below range")
    elif ber <= TOLERATED_BER[1]:
        out[ERRORS] = Cell(None, ber, "tolerance")
    else:
        out[ERRORS] = Cell(True, ber, "own ECC")
    return out


def matrix(models, points, speed: float, output: int, years: float) -> tuple[dict[str, Worst], dict[tuple[str, str], dict[str, Cell]]]:
    worst = worst_per_chip(models, points, speed, output, years)
    return worst, {(c, t.key): evaluate(t, w, years) for c, w in worst.items() for t in TECHNOLOGIES}
