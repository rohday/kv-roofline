"""Markdown reference of the memory technologies (docs/phase3-technologies.md), rendered from technologies.py.

`render()` returns the document; scripts/technologies/report.py writes it, and a test checks the file is current.
"""

from __future__ import annotations

import math
import re

from kvroofline.memory.technologies import (
    KINDS,
    PAPER_FILES,
    LABELS,
    MEASURES,
    SOURCES,
    TECHNOLOGIES,
    TIERS,
    UNITS,
    YEAR_S,
    Technology,
    Value,
)

TIER_TITLES = {
    "on-chip": "On-chip (tier 0)",
    "main": "Main memory (tier 1)",
    "capacity": "Capacity tier (tier 2)",
    "reference": "Reference only (checked against the requirements, not evaluated as tier designs)",
}

SUMMARY_FIELDS = (
    "read_latency_ns",
    "read_bandwidth_gb_s",
    "density_mib_per_mm2",
    "capacity_gb",
    "read_energy_pj_per_bit",
    "write_energy_pj_per_bit",
    "static_w_per_gib",
    "retention_s",
    "endurance_cycles",
)


def fmt(x: float) -> str:
    """A number in at most four significant figures; infinity as ∞."""
    if math.isinf(x):
        return "∞"
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e5 or a < 1e-3:
        s = f"{x:.3g}"
        if "e" not in s:
            return s
        m, e = s.split("e")
        return f"{m}e{int(e)}"
    if a >= 100:
        return f"{x:,.0f}" if x == round(x) else f"{x:,.1f}"
    return f"{x:.4g}"


def fmt_time(seconds: float) -> str:
    """Retention in a readable unit."""
    if math.isinf(seconds):
        return "∞"
    if seconds >= YEAR_S:
        return f"{seconds / YEAR_S:.3g} yr"
    if seconds >= 86400:
        return f"{seconds / 86400:.3g} d"
    if seconds >= 1:
        return f"{seconds:.3g} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds * 1e6:.3g} µs"


def fmt_value(field: str, x: float) -> str:
    return fmt_time(x) if field == "retention_s" else fmt(x)


def fmt_range(field: str, val: Value) -> str:
    if val.low == val.nominal == val.high:
        return "—"
    return f"{fmt_value(field, val.low)} – {fmt_value(field, val.high)}"


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def summary_table(tier: str) -> list[str]:
    techs = [t for t in TECHNOLOGIES if t.tier == tier]
    cols = [f for f in SUMMARY_FIELDS if any(getattr(t, f) is not None for t in techs)]
    head = ["Technology", "Unit"] + [f"{LABELS[f]} ({'' if f == 'retention_s' else UNITS[f]})".replace(" ()", "") for f in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for t in techs:
        row = [t.name, t.unit]
        for f in cols:
            val = getattr(t, f)
            row.append("—" if val is None else fmt_value(f, val.nominal))
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return lines


def detail_table(t: Technology) -> list[str]:
    lines = [
        "| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for measure, names in MEASURES.items():
        for f in names:
            val = getattr(t, f)
            if val is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    cell(c)
                    for c in (
                        measure,
                        LABELS[f],
                        fmt_value(f, val.nominal),
                        fmt_range(f, val),
                        "" if f == "retention_s" else UNITS[f],
                        val.kind,
                        "yes" if val.checked else "",
                        f"`{val.source}`" if val.source else "",
                        val.location,
                        val.note,
                    )
                )
                + " |"
            )
    return lines


# Quantities that do not apply to a tier (an absent write latency means "as the read latency").
NOT_APPLICABLE = {
    "on-chip": {"write_latency_ns", "capacity_gb", "channels", "queue_depth", "access_bytes", "link_bandwidth_gb_s",
                "link_energy_pj_per_bit"},
    "main": {"write_latency_ns", "density_mib_per_mm2", "link_bandwidth_gb_s", "link_energy_pj_per_bit"},
    "capacity": {"write_latency_ns", "density_mib_per_mm2"},
    "reference": {"write_latency_ns", "channels", "queue_depth", "link_bandwidth_gb_s", "link_energy_pj_per_bit"},
}
# Either quantity gives a technology's concurrency (requests in flight = channels x the controller queue, or given)
ALTERNATIVES = {"channels": "queue_depth", "queue_depth": "channels"}


def missing(t: Technology) -> list[str]:
    """Quantities of the seven measures that apply to the technology's tier but are not given."""
    skip = NOT_APPLICABLE[t.tier]
    return [LABELS[f] for names in MEASURES.values() for f in names
            if f not in skip and getattr(t, f) is None and (f not in ALTERNATIVES or getattr(t, ALTERNATIVES[f]) is None)
            and not (f == "queue_depth" and getattr(t, "channels") is None)]


def counts() -> tuple[int, int, dict[str, int]]:
    vals = [val for t in TECHNOLOGIES for val in t.values().values()]
    by_kind = {k: sum(1 for x in vals if x.kind == k) for k in KINDS}
    return len(vals), sum(1 for x in vals if x.checked), by_kind


def render() -> str:
    n, n_checked, by_kind = counts()
    out = [
        "# Phase 3 memory technologies",
        "",
        "**Generated** by `scripts/technologies/report.py` from `kvroofline/memory/technologies.py`. Edit the parameter "
        "file and regenerate; do not edit this document.",
        "",
        "This is the technology reference of the Phase 3 plan (`docs/phase3-plan.md`, Section 3). Every technology is "
        "described on the seven measures of `MAIN.md` (latency, bandwidth, density, energy per bit, retention, "
        "endurance, error rate), with the quantities the three-tier model needs: static power, ECC overhead, access "
        "size, channels (or requests in flight) and the link to the accelerator.",
        "",
        "## How to read the tables",
        "",
        "- **Nominal, low, high.** The nominal value is used by default; the low and high values bound the sensitivity "
        "analysis. A dash means no range was found, so low = nominal = high.",
        "- **Node.** Values are kept at their published node or product generation, without node scaling (decision of "
        "the plan, Section 10). The node or product is given for each technology.",
        "- **Units.** Bandwidth and capacity are per unit (the unit is named for each technology); capacity in GB of "
        "10⁹ bytes. On-chip density is in MiB per mm² and static power in W per GiB, as in `kvroofline/cost/params.py`; "
        "sources that give Mb/mm² are converted with Mb = 2²⁰ bits.",
        "- **Kind.** *published*: stated in the source; *derived*: computed from published values (the arithmetic is in "
        "the note); *secondary*: from a source that restates another, or from a paper's title or abstract only; "
        "*assumption*: not published, chosen as the note states; *property*: follows from the device class.",
        "- **Checked.** *yes* where the value was re-read in the source text when the parameter file was written. Other "
        "values come from paper titles and abstracts, vendor pages or secondary sources that the source search read but "
        "that were not re-opened.",
        "- **Static power.** Leakage (SRAM), refresh (gain cells) or background power (DRAM, flash). For the gain-cell "
        "and MRAM technologies only refresh is counted: their periphery leakage is not published, which favours them "
        "against SRAM.",
        "- **Energy.** Per bit at the memory, without the link. For the capacity tier the link to the accelerator is "
        "listed separately. SSD and Optane energies are whole-device power over bandwidth, so they include the "
        "controller and are upper bounds.",
        "",
        f"**Totals.** {len(TECHNOLOGIES)} technologies, {n} values: "
        + ", ".join(f"{by_kind[k]} {k}" for k in KINDS)
        + f"; {n_checked} re-read in their source.",
        "",
        "## Summary (nominal values)",
        "",
    ]
    for tier in TIERS:
        out += [f"### {TIER_TITLES[tier]}", ""] + summary_table(tier) + [""]

    out += [
        "## Agreement with the parameters of Phases 0 to 2",
        "",
        "The nominal values of the existing technologies are the values the model already uses, so the results of "
        "Phases 0 to 2 are unchanged (tested in `tests/test_technologies.py`):",
        "",
        "- planar SRAM: 0.36 mm² per MiB, 30 W/GiB leakage, 5.5 TB/s, 0.917 pJ/bit at 128 MiB "
        "(`kvroofline/cost/params.py`, `kvroofline/memory/hardware.py`);",
        "- HBM3, HBM3E, HBM4: 0.67, 1.0 and 2.0 TB/s per stack and 3.9, 3.0 and 2.2 pJ/bit (`kvroofline/cost/hbm.py`); "
        "75 mW/GiB background.",
        "",
        "**HBM read energy.** HBM3E (3.0 pJ/bit, experiment) and HBM4 (2.2 pJ/bit, scaled from HBM3E) are MemExplorer "
        "Table II values. The HBM3 value (3.9 pJ/bit, from HiKV's setup) is close to O'Connor et al.'s HBM2 figure of "
        "3.97 pJ/bit, so it is likely an HBM2-era number; it is kept so that earlier results do not move, with a range "
        "up to the 6.9 pJ/bit of the measured H200 memory rail (Olgun et al.), which includes idle power and is an "
        "upper bound. The cost model's own sensitivity range (3.0–5.74 pJ/bit, `kvroofline/cost/params.py`) is "
        "unchanged.",
        "",
        "## Technologies",
        "",
    ]
    for tier in TIERS:
        out += [f"### {TIER_TITLES[tier]}", ""]
        for t in (t for t in TECHNOLOGIES if t.tier == tier):
            out += [f"#### {t.name} (`{t.key}`)", "", f"Unit: {t.unit}. Basis: {t.basis}."]
            if t.note:
                out += ["", t.note]
            out += [""] + detail_table(t)
            gaps = missing(t)
            if gaps:
                out += ["", "Not given: " + ", ".join(gaps) + "."]
            out += [""]

    out += ["## Sources", "", "Keys as used in the tables and notes above. Full entries for citation are in "
            "`docs/references.md`, Section 3.", ""]
    out += [f"- `{k}`: {SOURCES[k]}" for k in sorted(SOURCES)]
    out += [""]
    return "\n".join(out)


REFERENCES_BEGIN = "<!-- BEGIN technologies (generated by scripts/technologies/report.py) -->"
REFERENCES_END = "<!-- END technologies -->"


def references_section(elsewhere: frozenset[str] = frozenset()) -> str:
    """Section 3 of docs/references.md: every technology source, with the values that cite it.

    Keys in `elsewhere` already have a full entry in another section; their row points there.
    """
    cited: dict[str, list[str]] = {k: [] for k in SOURCES}
    for t in TECHNOLOGIES:
        for f, val in t.values().items():
            if val.source:
                cited[val.source].append(f"{t.key} {LABELS[f].lower()}")
    lines = [
        REFERENCES_BEGIN,
        "",
        "Sources of `kvroofline/memory/technologies.py`; the value, location and kind of each are in "
        "`docs/phase3-technologies.md`.",
        "",
        "| Key | Reference | Cited by | PDF in `papers/` |",
        "|---|---|---|---|",
    ]
    for k in sorted(SOURCES):
        uses = ", ".join(cited[k]) if cited[k] else "notes and ranges"
        if k in elsewhere:
            lines.append(f"| `{k}` | Full entry above | {cell(uses)} | |")
        else:
            lines.append(f"| `{k}` | {cell(SOURCES[k])} | {cell(uses)} | {cell(PAPER_FILES.get(k, ''))} |")
    lines += ["", REFERENCES_END]
    return "\n".join(lines)


def splice_references(text: str) -> str:
    """docs/references.md with Section 3 replaced by `references_section()`."""
    i = text.index(REFERENCES_BEGIN)
    j = text.index(REFERENCES_END) + len(REFERENCES_END)
    outside = text[:i] + text[j:]
    elsewhere = frozenset(re.findall(r"^\| `([a-z0-9_]+)` \|", outside, flags=re.M))
    return text[:i] + references_section(elsewhere) + text[j:]
