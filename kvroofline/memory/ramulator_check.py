"""Effective bandwidth against Ramulator 2.1 (Phase 3 plan, Section 4 item 5 and Section 8 check 5).

The closed-loop sweep (scripts/ramulator/sweep.py, data in data/ramulator/closed_loop.csv) keeps N read requests of
g bytes in flight on one unit of each DRAM technology of the model (an HBM3 and an HBM4 stack, a DDR5 DIMM, an LPDDR5
package) with the controller configuration of the plan (Section 11, item 2) and records the achieved bandwidth; the
same sweep with Ramulator's default controller (data/ramulator/closed_loop_default.csv) is kept for comparison. Three
predictions are compared with it, each from parameters measured in the same sweep: the unloaded latency L0 (one transaction, N = 1)
and the peak P (the highest bandwidth of the sweep).

- A, the plan's formula: BW = min(P, N g / L0).
- B, with the transfer time of the request: BW = min(P, N g / (L0 + g / P)). Little's law for N requests that each
  take L0 + g/P without contention; A is its limit for g << P L0.
- C, B with a row-locality efficiency: BW = min(eta(g) P, N g / (L0 + g / P)), eta(g) = k / (k + k0) with
  k = max(1, g / (channels x transaction bytes)) the transactions a request places in each channel. A random request
  opens a new row in every channel it touches; each row miss costs k0 transaction times. k0 is fitted to the plateau
  of each request size, the highest bandwidth over N.

`render()` returns docs/phase3-ramulator.md; scripts/ramulator/report.py writes it, and a test checks it is current.
"""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ramulator" / "closed_loop.csv"
DEFAULT_DATA = ROOT / "data" / "ramulator" / "closed_loop_default.csv"  # Ramulator's default controller, for comparison
OVERFLOW_N = 64  # above this many requests in flight with more transactions per channel than its queue: overflow
K0_GRID = [i / 100 for i in range(1, 501)]  # fit of k0 by grid search (transaction times per row miss)

# Configurations simulated (scripts/ramulator/sweep.py) and their technologies in kvroofline/memory/technologies.py
SIMULATED = {
    "HBM3": "One stack: 16 channels (2 pseudo-channels each), HBM3_16Gb_8hi, HBM3_6400Mbps, HBM34 controller",
    "HBM4": "One stack: 32 channels (2 pseudo-channels each), HBM4_32Gb_8Hi, HBM4_8000Mbps, HBM34 controller",
    "DDR5": "One DIMM: two 32-bit subchannels, DDR5_16Gb_x8, DDR5_4800AN, GenericDDR controller",
    "LPDDR5": "One x64 package: four x16 channels, LPDDR5_16Gb_x16, LPDDR5_6400, LPDDR5 controller",
}
# Pin bandwidth of the simulated unit: data bus width x data rate (HBM3 1024 bits at 6.4 Gb/s, HBM4 2048 bits at
# 8 Gb/s, DDR5 64 bits at 4.8 Gb/s, LPDDR5 64 bits at 6.4 Gb/s)
NOMINAL_GB_S = {"HBM3": 819.2, "HBM4": 2048.0, "DDR5": 38.4, "LPDDR5": 51.2}
APPLIES_TO = {"HBM3": ("hbm3", "hbm3e"), "HBM4": ("hbm4",), "DDR5": ("cxl-ddr5",), "LPDDR5": ("lpddr5x",)}
RAMULATOR_COMMIT = "7bead6c"  # Ramulator 2.1


@dataclass(frozen=True)
class Point:
    standard: str
    channels: int
    tx_bytes: int
    read_buffer: int  # reads queued per controller (one controller per channel)
    in_flight: int
    request_bytes: int
    bandwidth: float  # GB/s
    latency: float  # ns


@dataclass(frozen=True)
class Fit:
    standard: str
    channels: int
    tx_bytes: int
    l0_ns: float  # unloaded latency of one transaction
    peak_gb_s: float  # highest bandwidth of the sweep
    k0: float  # row-miss cost in transaction times

    @property
    def stripe_bytes(self) -> float:
        """Bytes a request spans to place one transaction in every channel of the unit."""
        return self.channels * self.tx_bytes

    def transactions_per_channel(self, g: float) -> float:
        return max(1.0, g / self.stripe_bytes)

    def efficiency(self, g: float) -> float:
        k = self.transactions_per_channel(g)
        return k / (k + self.k0)

    def predict_a(self, n: int, g: float) -> float:
        return min(self.peak_gb_s, n * g / self.l0_ns)

    def predict_b(self, n: int, g: float) -> float:
        return min(self.peak_gb_s, n * g / (self.l0_ns + g / self.peak_gb_s))

    def predict_c(self, n: int, g: float) -> float:
        return min(self.efficiency(g) * self.peak_gb_s, n * g / (self.l0_ns + g / self.peak_gb_s))


def load(path: Path = DATA) -> list[Point]:
    with path.open(newline="") as f:
        return [
            Point(r["standard"], int(r["channels"]), int(r["tx_bytes"]), int(r["read_buffer"]), int(r["in_flight"]),
                  int(r["request_bytes"]), float(r["bandwidth_gb_s"]), float(r["latency_ns"]))
            for r in csv.DictReader(f)
        ]


def plateau(points: list[Point], g: int) -> float:
    """The highest bandwidth requests of g bytes reach, over the requests in flight."""
    return max(p.bandwidth for p in points if p.request_bytes == g)


def fit(points: list[Point], standard: str) -> Fit:
    mine = [p for p in points if p.standard == standard]
    first = mine[0]
    l0 = next(p.latency for p in mine if p.in_flight == 1 and p.request_bytes == first.tx_bytes)
    peak = max(p.bandwidth for p in mine)
    sizes = sorted({p.request_bytes for p in mine})

    def loss(k0: float) -> float:
        f = Fit(standard, first.channels, first.tx_bytes, l0, peak, k0)
        return sum(math.log(f.efficiency(g) * peak / plateau(mine, g)) ** 2 for g in sizes)

    k0 = min(K0_GRID, key=loss)
    return Fit(standard, first.channels, first.tx_bytes, l0, peak, k0)


def regime(f: Fit, p: Point) -> str:
    """'latency' below half the knee (N g / (L0 + g/P) < P/2), 'bandwidth' above twice it, else 'knee'. Points with
    more transactions per channel in flight than its controller queues, at N above 64, are 'overflow'."""
    if p.in_flight * f.transactions_per_channel(p.request_bytes) > p.read_buffer and p.in_flight > OVERFLOW_N:
        return "overflow"
    demand = p.in_flight * p.request_bytes / (f.l0_ns + p.request_bytes / f.peak_gb_s)
    if demand < f.peak_gb_s / 2:
        return "latency"
    if demand > 2 * f.peak_gb_s:
        return "bandwidth"
    return "knee"


def errors(f: Fit, points: list[Point], which: str) -> list[float]:
    pred = {"A": f.predict_a, "B": f.predict_b, "C": f.predict_c}[which]
    return [pred(p.in_flight, p.request_bytes) / p.bandwidth - 1 for p in points]


REGIMES = ("latency", "knee", "bandwidth", "overflow")


def summary(points: list[Point]) -> dict[str, dict[str, dict[str, tuple[float, float, int]]]]:
    """standard -> regime -> formula -> (median |error|, largest |error|, points)."""
    out = {}
    for standard in SIMULATED:
        f = fit(points, standard)
        mine = [p for p in points if p.standard == standard]
        out[standard] = {}
        for reg in REGIMES + ("all",):
            sel = mine if reg == "all" else [p for p in mine if regime(f, p) == reg]
            if not sel:
                continue
            out[standard][reg] = {}
            for which in "ABC":
                e = [abs(x) for x in errors(f, sel, which)]
                out[standard][reg][which] = (statistics.median(e), max(e), len(e))
    return out


def pct(x: float) -> str:
    return f"{100 * x:.0f}%" if abs(x) >= 0.095 else f"{100 * x:.1f}%"


def render(points: list[Point] | None = None, default: list[Point] | None = None) -> str:
    points = load() if points is None else points
    default = load(DEFAULT_DATA) if default is None else default
    fits = {s: fit(points, s) for s in SIMULATED}
    summ = summary(points)
    queues = {s: next(p.read_buffer for p in points if p.standard == s) for s in SIMULATED}
    out = [
        "# Phase 3 effective bandwidth against Ramulator 2.1",
        "",
        "**Generated** by `scripts/ramulator/report.py` from `data/ramulator/closed_loop.csv` and "
        "`data/ramulator/closed_loop_default.csv` (written by `scripts/ramulator/sweep.py`) and "
        "`kvroofline/memory/ramulator_check.py`. Do not edit this document.",
        "",
        "Check 5 of the Phase 3 plan (Section 8): the effective bandwidth of the three-tier model (Little's law, "
        "Section 4 item 5) against a cycle-level DRAM simulator. A closed-loop frontend (`scripts/ramulator/"
        "closed_loop.cpp`) keeps N read requests of g bytes in flight; each request is split into the memory's "
        "transactions at consecutive addresses, the base addresses are random and aligned to g, and a new request "
        "starts when one completes. Each channel has its own controller (FR-FCFS scheduling, open-row policy, "
        "all-bank refresh), and consecutive transactions go to consecutive channels. Within a channel, addresses are "
        "mapped with MOP4CLXOR (four consecutive transactions in one row, then the next pseudo-channel, bank group and "
        "bank, with the bank bits XORed with the row), and each controller queues 64 reads per independent channel "
        "(128 for an HBM channel of two pseudo-channels). Why this configuration and not Ramulator's default: "
        "see *Controller configuration* below and the plan, Section 11, item 2.",
        "",
        "## Configurations",
        "",
        "| Standard | Configuration | Transaction (B) | Stripe (B) | Read queue | L0 (ns) | Peak (GB/s) | Pin bandwidth "
        "(GB/s) | Peak / pin | k0 | Applied to |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, f in fits.items():
        out.append(f"| {s} | {SIMULATED[s]} | {f.tx_bytes} | {f.stripe_bytes:.0f} | {queues[s]} | {f.l0_ns:.1f} | "
                   f"{f.peak_gb_s:.1f} | {NOMINAL_GB_S[s]:.1f} | {pct(f.peak_gb_s / NOMINAL_GB_S[s])} | {f.k0:.2f} | "
                   f"{', '.join(APPLIES_TO[s])} |")
    out += [
        "",
        "L0 is the latency of one transaction with nothing else in flight; the peak is the highest bandwidth of the "
        "sweep; the pin bandwidth is the data bus width times the data rate. The stripe is the bytes a request spans "
        "to place one transaction in every channel (channels × transaction bytes). The read queue is per controller "
        f"(one per channel). Ramulator 2.1, commit {RAMULATOR_COMMIT}. Combinations with more than 8 MiB in flight are "
        "not simulated (deep in the queue-overflow regime).",
        "",
        "The fits stand for the technologies of the model as listed: HBM3 for HBM3 and HBM3E, HBM4 for HBM4, DDR5 for "
        "DDR5 behind CXL and LPDDR5 for LPDDR5X (the same LPDDR5 core at a higher data rate). Some HBM3 core timings "
        "of Ramulator 2.1 are its own estimates (marked as such in its preset). The check concerns the form of the "
        "formula, with L0 and the peak taken from the simulation itself; the model keeps the product peak of each "
        "technology, and the share of it that is sustained belongs to the efficiency factor η of Phases 0 to 2.",
        "",
        "## Controller configuration",
        "",
        "The same sweep with Ramulator's default controller (address mapping RoBaRaCoCh, 32 reads queued per "
        "controller; `sweep.py --default-controller`):",
        "",
        "| Standard | Peak, default (GB/s) | Peak / pin, default | Peak, used (GB/s) | Peak / pin, used | Largest request, "
        "default: plateau (GB/s) |",
        "|---|---|---|---|---|---|",
    ]
    for s, f in fits.items():
        mine = [p for p in default if p.standard == s]
        if not mine:
            continue
        dpeak = max(p.bandwidth for p in mine)
        gmax = max(p.request_bytes for p in mine)
        out.append(f"| {s} | {dpeak:.1f} | {pct(dpeak / NOMINAL_GB_S[s])} | {f.peak_gb_s:.1f} | "
                   f"{pct(f.peak_gb_s / NOMINAL_GB_S[s])} | {gmax // 1024} KiB: {plateau(mine, gmax):.1f} |")
    out += [
        "",
        "With RoBaRaCoCh, the transactions of a contiguous request that fall in one channel are columns of one row of "
        "one bank and one pseudo-channel, so a stream uses half of an HBM channel's data bus and is paced by the "
        "same-bank column-to-column time; with 32 queued reads per controller, Little's law caps an HBM3 channel at "
        "about 32 × 32 B per loaded latency, about half of its 51.2 GB/s. Larger requests then reach less of the peak "
        "than 4 KiB ones, a shape no row-locality efficiency can represent. Real controllers interleave banks and "
        "pseudo-channels below the row and hold more reads per channel; the configuration used does both.",
        "",
        "## Formulas",
        "",
        "- **A** (plan, Section 4 item 5): BW = min(P, N g / L0).",
        "- **B**: BW = min(P, N g / (L0 + g/P)), Little's law for N requests that each take the unloaded latency "
        "plus their own transfer time. A is its limit for g ≪ P L0.",
        "- **C**: B with the row-locality efficiency of the plateau, BW = min(η(g) P, N g / (L0 + g/P)), "
        "η(g) = k / (k + k0), k = max(1, g / (channels × transaction bytes)). A random request opens a new row in "
        "each channel it touches, and a row miss costs k0 transaction times; k0 is fitted to the plateau of each "
        "request size, the highest bandwidth it reaches over N.",
        "",
        "## Errors",
        "",
        "Median and largest |predicted / simulated − 1| by regime. *Latency*: demand N g / (L0 + g/P) below half the "
        "peak; *bandwidth*: above twice the peak; *knee*: between; *overflow*: more transactions per channel in "
        "flight than its controller queues, at N above 64.",
        "",
        "| Standard | Regime | Points | A median | A max | B median | B max | C median | C max |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SIMULATED:
        for reg, row in summ[s].items():
            n = row["A"][2]
            cells = [f"{pct(row[w][0])} | {pct(row[w][1])}" for w in "ABC"]
            out.append(f"| {s} | {reg} | {n} | " + " | ".join(cells) + " |")
    out += ["", "## Plateau by request size (highest bandwidth over N)", "",
            "| Standard | Request (B) | Transactions per channel k | Simulated (GB/s) | Share of peak | η(g) P (GB/s) |",
            "|---|---|---|---|---|---|"]
    for s, f in fits.items():
        for g in sorted({p.request_bytes for p in points if p.standard == s}):
            sim = plateau([p for p in points if p.standard == s], g)
            out.append(f"| {s} | {g} | {f.transactions_per_channel(g):.3g} | {sim:.1f} | {pct(sim / f.peak_gb_s)} | "
                       f"{f.efficiency(g) * f.peak_gb_s:.1f} |")
    out += ["", "## Simulated bandwidth (GB/s) by requests in flight", ""]
    for s in SIMULATED:
        mine = [p for p in points if p.standard == s]
        ns = sorted({p.in_flight for p in mine})
        out += [f"{s}:", "", "| g (B) | " + " | ".join(f"N={n}" for n in ns) + " |", "|" + "---|" * (len(ns) + 1)]
        for g in sorted({p.request_bytes for p in mine}):
            bw = {p.in_flight: p.bandwidth for p in mine if p.request_bytes == g}
            out.append(f"| {g} | " + " | ".join(f"{bw[n]:.1f}" if n in bw else "—" for n in ns) + " |")
        out.append("")
    out += ["## Latency (ns) by requests in flight, smallest request", ""]
    for s in SIMULATED:
        mine = [p for p in points if p.standard == s]
        g0 = min(p.request_bytes for p in mine)
        lat = {p.in_flight: p.latency for p in mine if p.request_bytes == g0}
        ns = sorted(lat)
        out += [f"{s}, g = {g0} B:", "", "| " + " | ".join(f"N={n}" for n in ns) + " |", "|" + "---|" * len(ns),
                "| " + " | ".join(f"{lat[n]:.1f}" for n in ns) + " |", ""]
    lat = [s for s in SIMULATED if "latency" in summ[s]]
    b_lat = max(summ[s]["latency"]["B"][1] for s in lat)
    a_lat = max(summ[s]["latency"]["A"][1] for s in lat)
    b_med = {s: summ[s]["latency"]["B"][0] for s in lat}
    out += [
        "## Reading",
        "",
        "- **Latency-bound regime.** B predicts the simulated bandwidth within a median of "
        + ", ".join(f"{pct(v)} ({s})" for s, v in b_med.items())
        + f" (largest {pct(b_lat)}); A, which leaves out the transfer time of the request, is off by up to "
        f"{pct(a_lat)}. B takes the unloaded latency L0, while the simulated latency grows with the requests in "
        "flight well before the peak (bank conflicts between random requests and queueing; table above), so B "
        "overestimates the bandwidth as N grows toward the knee. C keeps this error, since it changes only the "
        "plateau.",
        "- **Plateau.** The bandwidth a request size reaches depends on row locality: a request no larger than the "
        "stripe places at most one transaction in each channel and opens a new row for it. Share of the peak reached "
        "at the stripe, and the request size at which η(g) reaches 90% (9 k0 stripes):",
        "",
        "| Standard | Stripe (B) | Simulated at the stripe | η = 90% at |",
        "|---|---|---|---|",
    ]
    for s, f in fits.items():
        mine = [p for p in points if p.standard == s]
        at = max((g for g in {p.request_bytes for p in mine} if g <= f.stripe_bytes), default=None)
        share = pct(plateau(mine, at) / f.peak_gb_s) if at else "—"
        need = 9 * f.k0 * f.stripe_bytes
        size = f"{need:.0f} B" if need < 1024 else f"{need / 1024:.3g} KiB"
        out.append(f"| {s} | {f.stripe_bytes:.0f} | {share} | {size} |")
    knees = ", ".join(f"{s} {f.peak_gb_s * f.l0_ns / f.stripe_bytes:.0f} (queue {queues[s]})" for s, f in fits.items())
    out += [
        "",
        f"- **Queue depth.** The knee lies at N g ≈ P L0, that is {knees} transactions per channel. The model keeps "
        "64 requests in flight per independent channel (`QUEUE_DEPTH` in `kvroofline/memory/three_tier.py`, the "
        "queue simulated here), which reaches the plateau where the knee lies below the queue.",
        "- **Overflow.** With many more transactions in flight than the queues hold, a request's transactions wait "
        "behind those of others in every channel, and the bandwidth can fall below the plateau; the model, which "
        "keeps a fixed number of requests in flight, does not represent this.",
        "",
    ]
    return "\n".join(out)
