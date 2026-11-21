"""Verification of the Phase 3 closed forms (Phase 3 plan, Section 8): `kvroofline/analysis/three_tier_forms.py` against
the three-tier model (`kvroofline/memory/three_tier.py`).

Run from the repository root:

    python -m kvroofline.dse.verify_phase3            # report, about a minute
    python -m kvroofline.dse.verify_phase3 --check    # the same, exit status 1 if any check fails
    python -m kvroofline.dse.verify_phase3 --models Llama-3-8B DeepSeek-V3

Sections, by item of plan Section 8 (item 1, regression, is the snapshot comparison of `scripts/regression/`; item 5,
Ramulator, is `docs/phase3-ramulator.md`):

    limiting cases (2)   the two-tier hardware of Phases 0 to 2 reproduces `evaluate`; one tier is the flat roofline;
                         infinite concurrency gives the peak; an on-chip technology with the SRAM values is the SRAM tier
    requirements (3)     per-class requirements summed against the closed-form totals (read and write bandwidth,
                         capacity); bytes stored in tiers 1 and 2 against W_s + F + S for every placement
    transcription (4)    every workload of the grid (20 models; contexts 2K to 1M; batch 1, 16 and 128; BF16, INT4 and
                         2-bit KIVI KV; dense and Quest with 2,048 tokens; plain and speculative decoding) on every design
                         (5 HBM3 or 6 HBM4 stacks; no tier 0, 256 MiB SRAM or 4 GiB IGZO; no tier 2, four LPDDR5X packages
                         or two NAND SSDs) and placement: tier times, the summed and prefetch step times from the closed
                         forms against the model, on ideal tiers (peak bandwidth) with the read accounting of Phases 0 to 2.
                         Agreement shows the forms are transcribed correctly; it does not test the model.
    corrections          the same grid with the KV writes and with the real tiers (row-locality efficiency, latency, access
                         size): how far the model moves from the closed forms, reported (no pass threshold)
    independent (4)      by bisection on the model's own output: the tier-2 bandwidth at which the prefetch bound stops
                         adding time and at which the serial and the prefetch-bound slowdowns reach 10 %, the request size at which each real
                         tier reaches 50 % and 90 % of its peak, the on-chip capacity for a gain of 1.2 and the largest gain
                         over context, the hot-KV share for a gain of 1.2, the capacity wall with a tier 2, and the
                         refresh decision of gain cells against L_out t / tau <= retention
    maps (7, step 6)     the map driver of `kvroofline.dse.phase3` with the Phase 2 accounting, designs and classes
                         against the maps of `kvroofline.dse.phase2`, cell by cell (winner, binding limit, designs,
                         metrics), for the reference models among `--models`; and its selector against the reference
                         selection of `kvroofline.dse.select` on Phase 3 workloads with every class
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from kvroofline.analysis import three_tier_forms as tf
from kvroofline.cost.energy import GiB, MiB
from kvroofline.cost.hbm import BASELINE_HBM, HBM_GENERATIONS, HBMConfig
from kvroofline.dse.phase2 import weight_chip_count
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.memory.requirements import requirements
from kvroofline.workload import BF16, INT2_KIVI, INT4, QuestSparsity, SpeculativeDecoding, decode_step
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

TOL = 1e-9  # relative tolerance of the transcription checks
BISECT_TOL = 1e-3  # relative tolerance of the bisection checks
CONTEXTS = (2048, 32768, 131072, 1048576)
BATCHES = (1, 16, 128)
FORMATS = (BF16, INT4, INT2_KIVI)
QUEST = QuestSparsity(2048)
SPEC = SpeculativeDecoding(3, 0.8)
EPS = 0.10  # serial slowdown budget of the independent check


@dataclass
class Check:
    section: str
    name: str
    passed: bool
    detail: str


def rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def ideal(t: tt.Tier | None) -> tt.Tier | None:
    """The tier at its peak bandwidth: no row-locality efficiency, no Little's law limit, no access-size rounding."""
    return None if t is None else replace(t, latency_s=0.0, row_miss_k0=0.0, access_bytes=0.0)


MAINS = {"5x HBM3": BASELINE_HBM, "6x HBM4": HBMConfig(HBM_GENERATIONS[2], 6)}
ON_CHIP = {"none": None, "256 MiB SRAM": ("sram", 256 * MiB), "4 GiB IGZO": ("edram-os", 4 * GiB)}
CAPACITY = {"none": None, "4x LPDDR5X": ("lpddr5x", 4), "2x SSD": ("ssd", 2)}


@lru_cache(maxsize=None)
def tiers(main: str, on: str, cap: str, real: bool) -> tuple:
    t1 = tt.main_tier(MAINS[main])
    t0 = None if ON_CHIP[on] is None else tt.on_chip_tier(ON_CHIP[on][0], capacity=ON_CHIP[on][1])
    t2 = None if CAPACITY[cap] is None else tt.capacity_tier(*CAPACITY[cap])
    return (t0, t1, t2) if real else (ideal(t0), ideal(t1), ideal(t2))


def workloads(models: list[str]):
    for name in models:
        m = ZOO[name]
        n = weight_chip_count(m) or 8
        for c in CONTEXTS:
            for b in BATCHES:
                for fmt in FORMATS:
                    for sp in (None, QUEST):
                        for spec in (None, SPEC) if b == 16 else (None,):
                            yield m, n, c, b, fmt, sp, spec


def form_times(tr: tf.Traffic, placement: str, t0, t1, t2, n: int) -> tuple[float, float, float] | None:
    """(t_0, t_1, t_2) of the closed forms, or None where no form applies (hot KV with sparse reads)."""
    cap0 = t0.capacity * n if t0 else 0.0
    bw0 = t0.read_bandwidth * n if t0 else math.inf
    cap1, bw1 = t1.capacity * n, t1.read_bandwidth * n
    bw2 = t2.read_bandwidth * n if t2 else math.inf
    if placement == tt.BASELINE:
        a0, a1 = tf.baseline_memory_time(tr, cap0, bw0, bw1)
        return a0, a1, 0.0
    if placement == tt.HOT_KV:
        a0, a1 = tf.hot_kv_memory_time(tr, cap0, bw0, bw1)
        return a0, a1, 0.0
    if placement == tt.COLD_KV:
        return tf.cold_kv_memory_time(tr, cap0, cap1, bw0, bw1, bw2)
    return tf.expert_offload_memory_time(tr, cap0, cap1, bw0, bw1, bw2)


def placements(m, t0, t2, sp):
    out = [tt.BASELINE]
    if t0 is not None and sp is None:
        out.append(tt.HOT_KV)
    if t2 is not None:
        out.append(tt.COLD_KV)
        if m.moe is not None:
            out.append(tt.EXPERT_OFFLOAD)
    return out


# --- limiting cases (plan Section 8, item 2) ---------------------------------------------------------------------


def limiting_cases(models: list[str]) -> list[Check]:
    worst = 0.0
    for name in models:
        m = ZOO[name]
        for c in (4096, 131072):
            step = decode_step(m, c, 16)
            ref = evaluate(step, BASELINE)
            r = tt.evaluate_three_tier(step, tt.design_from_hardware(BASELINE), writes=False)
            worst = max(worst, rel(r.t_summed, ref.t_summed))
    out = [Check("limiting cases", "two-tier hardware of Phases 0 to 2 reproduces evaluate", worst < TOL, f"largest difference {worst:.1e}")]
    step = decode_step(ZOO["Llama-3-8B"], 32768, 16)
    flat = replace(ideal(tt.main_tier(BASELINE_HBM)), capacity=math.inf)
    r = tt.evaluate_three_tier(step, tt.Design("flat", flat, BASELINE.peak_flops), writes=False)
    expect = max(step.flops / BASELINE.peak_flops, (step.weight_bytes + step.kv_traffic_bytes + step.state_traffic_bytes) / flat.read_bandwidth)
    out.append(Check("limiting cases", "a single tier is the flat roofline", rel(r.t_summed, expect) < TOL, f"difference {rel(r.t_summed, expect):.1e}"))
    real = tt.main_tier(BASELINE_HBM)
    inf = replace(real, outstanding=math.inf)
    g = 2**30
    out.append(Check("limiting cases", "infinite concurrency gives the plateau eta(g) P",
                     rel(inf.effective_bandwidth(real.read_bandwidth, g), real.efficiency(g) * real.read_bandwidth) < TOL, "1 GiB reads"))
    sram = tt.on_chip_tier("sram", capacity=BASELINE.sram_capacity, ecc=False)
    two = tt.design_from_hardware(BASELINE)
    d = replace(two, on_chip=replace(sram, read_pj_per_bit=two.on_chip.read_pj_per_bit, write_pj_per_bit=two.on_chip.write_pj_per_bit,
                                     static_w=two.on_chip.static_w))
    a = tt.evaluate_three_tier(step, d, writes=False).t_summed
    b = tt.evaluate_three_tier(step, two, writes=False).t_summed
    out.append(Check("limiting cases", "an on-chip technology with the SRAM values is the SRAM tier", rel(a, b) < TOL, f"difference {rel(a, b):.1e}"))
    return out


# --- requirements and transcription (plan Section 8, items 3 and 4) ---------------------------------------------------


def transcription(models: list[str]) -> tuple[list[Check], list[str]]:
    req_worst = store_worst = 0.0
    worst = defaultdict(float)  # placement -> largest relative difference
    counts = defaultdict(int)
    corr = defaultdict(lambda: (0.0, ""))  # (correction, reads) -> (largest relative change of t_summed, where)
    for m, n, c, b, fmt, sp, spec in workloads(models):
        step = decode_step(m, c, b, fmt, sp, speculative=spec, output_tokens=1024)
        tr = tf.traffic(m, c, b, fmt, sp, speculative=spec)
        # requirements
        reqs = requirements(step, 50.0)
        rd, wr, cap = tf.requirement_totals(tr, 50.0)
        req_worst = max(req_worst, rel(sum(r.read_bandwidth for r in reqs), rd), rel(sum(r.write_bandwidth for r in reqs), wr),
                        rel(sum(r.capacity_bytes for r in reqs), cap))
        for main in MAINS:
            for on in ON_CHIP:
                for capk in CAPACITY:
                    t0, t1, t2 = tiers(main, on, capk, False)
                    r0, r1, r2 = tiers(main, on, capk, True)
                    design = tt.Design("d", t1, BASELINE.peak_flops, t0, t2, n_chips=n)
                    real = tt.Design("d", r1, BASELINE.peak_flops, r0, r2, n_chips=n)
                    for pl in placements(m, t0, t2, sp):
                        res = tt.evaluate_three_tier(step, design, pl, moe=m.moe, writes=False)
                        ft = form_times(tr, pl, t0, t1, t2, n)
                        tc = tr.flops / (BASELINE.peak_flops * n)
                        summed = max(tc, sum(ft))
                        prefetch = max(tc, ft[0] + ft[1], ft[2])
                        d = max(rel(res.t_summed, summed), rel(res.t_prefetch, prefetch),
                                *(abs(u.time - f) / max(res.t_memory, 1e-30) for u, f in zip(res.tiers, ft)))
                        worst[pl] = max(worst[pl], d)
                        counts[pl] += 1
                        stored = res.tiers[1].stored_bytes + res.tiers[2].stored_bytes
                        store_worst = max(store_worst, rel(stored, tr.capacity_bytes))
                        where = (f"{m.name}, C = {c:,}, B = {b}, {fmt.name}{', Quest' if sp else ''}{', speculative' if spec else ''}, "
                                 f"{main}, tier 0 {on}, tier 2 {capk}, {pl}")
                        reads = "Quest" if sp else "dense"
                        w = tt.evaluate_three_tier(step, design, pl, moe=m.moe, writes=True)
                        key = ("KV writes (writes=True)", reads)
                        corr[key] = max(corr[key], (w.t_summed / res.t_summed - 1, where))
                        rr = tt.evaluate_three_tier(step, real, pl, moe=m.moe, writes=False)
                        key = ("real tiers (row locality, latency, access size)", reads)
                        corr[key] = max(corr[key], (rr.t_summed / res.t_summed - 1, where))
    checks = [
        Check("requirements", "per-class requirements sum to the closed-form totals (read, write, capacity)", req_worst < TOL,
              f"largest difference {req_worst:.1e}"),
        Check("requirements", "bytes stored in tiers 1 and 2 equal W_s + F + S, every placement", store_worst < TOL,
              f"largest difference {store_worst:.1e}"),
    ]
    for pl in worst:
        checks.append(Check("transcription", f"{pl}: tier times, summed and prefetch bounds", worst[pl] < TOL,
                            f"{counts[pl]:,} evaluations, largest difference {worst[pl]:.1e}"))
    lines = [f"  {k}, {reads} reads: step time up to {100 * v:.1f}% above the closed form ({where})"
             for (k, reads), (v, where) in sorted(corr.items())]
    return checks, lines


# --- independent checks (plan Section 8, item 4) -----------------------------------------------------------------------


def bisect(f, lo: float, hi: float, rel_tol: float = 1e-6, log: bool = True) -> float:
    """Smallest x in [lo, hi] with f(x) true (f monotone)."""
    for _ in range(200):
        mid = math.sqrt(lo * hi) if log else (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
        if hi / lo - 1 < rel_tol:
            break
    return hi


def independent(models: list[str]) -> list[Check]:
    out = []
    t1 = ideal(tt.main_tier(BASELINE_HBM))
    lp = ideal(tt.capacity_tier("lpddr5x", 4))
    # capacity-tier bandwidth: cold KV and expert offload, beyond the wall
    pre_worst = bud_worst = pbud_worst = 0.0
    cases = 0
    for name in models:
        m = ZOO[name]
        n = weight_chip_count(m) or 8
        for c, b in ((131072, 64), (1048576, 16)):
            step = decode_step(m, c, b)
            tr = tf.traffic(m, c, b)
            for pl in [tt.COLD_KV] + ([tt.EXPERT_OFFLOAD] if m.moe else []):
                m1, k2 = (tf.cold_kv_bytes if pl == tt.COLD_KV else tf.expert_offload_bytes)(tr, t1.capacity * n)
                if k2 == 0 or k2 >= m1 + k2:
                    continue

                def run(bw2: float, placement: str = pl):
                    d = tt.Design("d", t1, 1e30, None, replace(lp, read_bandwidth=bw2 / n, capacity=math.inf), n_chips=n)
                    return tt.evaluate_three_tier(step, d, placement, moe=m.moe, writes=False)

                t_free = run(1e30).t_prefetch
                found = bisect(lambda bw: run(bw).t_prefetch <= t_free * (1 + 1e-12), 1e6, 1e18)
                pre_worst = max(pre_worst, rel(found, tf.capacity_bandwidth_prefetch(m1, k2, t1.read_bandwidth * n)))
                unlimited = tt.evaluate_three_tier(step, tt.Design("d", replace(t1, capacity=math.inf), 1e30, n_chips=n),
                                                   writes=False).t_summed
                found = bisect(lambda bw: run(bw).t_summed <= unlimited * (1 + EPS), 1e6, 1e18)
                bud_worst = max(bud_worst, rel(found, tf.capacity_bandwidth_budget(m1, k2, t1.read_bandwidth * n, EPS)))
                found = bisect(lambda bw: run(bw).t_prefetch <= unlimited * (1 + EPS), 1e6, 1e18)
                pbud_worst = max(pbud_worst, rel(found, tf.capacity_bandwidth_prefetch_budget(m1, k2, t1.read_bandwidth * n, EPS)))
                cases += 1
    out.append(Check("independent", "tier-2 bandwidth at which the prefetch bound stops adding time, by bisection",
                     pre_worst < BISECT_TOL, f"{cases} cases (cold KV, expert offload), largest difference {pre_worst:.1e}"))
    out.append(Check("independent", f"tier-2 bandwidth for a serial slowdown of {EPS:.0%}, by bisection", bud_worst < BISECT_TOL,
                     f"{cases} cases, largest difference {bud_worst:.1e}"))
    out.append(Check("independent", f"tier-2 bandwidth for a prefetch-bound slowdown of {EPS:.0%}, by bisection",
                     pbud_worst < BISECT_TOL, f"{cases} cases, largest difference {pbud_worst:.1e}"))

    # request size for a share of the peak, real tiers
    worst, parts = 0.0, []
    for label, tier in (("5x HBM3", tt.main_tier(BASELINE_HBM)), ("6x HBM4", tt.main_tier(HBMConfig(HBM_GENERATIONS[2], 6))),
                        ("4x LPDDR5X", tt.capacity_tier("lpddr5x", 4)), ("2x CXL DDR5", tt.capacity_tier("cxl-ddr5", 2)),
                        ("HBF", tt.capacity_tier("hbf", 1)), ("SSD", tt.capacity_tier("ssd", 1))):
        for s in (0.5, 0.9):
            g = tf.request_bytes_for_share(s, tier.row_miss_k0, tier.stripe_bytes, tier.read_bandwidth, tier.latency_s,
                                           tier.outstanding, tier.access_bytes)
            found = bisect(lambda x: tier.effective_bandwidth(tier.read_bandwidth, x) >= s * tier.read_bandwidth * (1 - 1e-12), 1.0, 1e12)
            moved = tier.bytes_moved(found, found)
            worst = max(worst, rel(moved, g))
            parts.append(f"{label} {s:.0%}: {g / 1024:.3g} KiB")
    out.append(Check("independent", "request size for 50 % and 90 % of the peak, by bisection on the real tiers", worst < BISECT_TOL,
                     f"largest difference {worst:.1e}; " + ", ".join(parts)))

    # on-chip capacity for a gain of 1.2, and the largest gain over context (dense reads, memory-bound, uniform models)
    worst_cap = worst_peak = 0.0
    base0 = ideal(tt.on_chip_tier("sram", capacity=BASELINE.sram_capacity))
    for name in [x for x in models if ZOO[x].is_uniform]:
        m = ZOO[name]
        tr0 = tf.traffic(m, 4096, 16)
        for key in ("sram-3d", "edram-os", "sot-mram"):
            tech = ideal(tt.on_chip_tier(key, capacity=GiB))
            q, q0 = tech.read_bandwidth / t1.read_bandwidth, base0.read_bandwidth / t1.read_bandwidth
            x = tf.on_chip_x_for_gain(1.2, q, base0.capacity / tr0.weights_read, q0)
            if x is None:
                continue
            cap = x * tr0.weights_read

            def gain(context: float, capacity: float) -> float:
                step = decode_step(m, context, 16)
                base = tt.evaluate_three_tier(step, tt.Design("b", t1, 1e30, base0), writes=False).t_summed
                new = tt.evaluate_three_tier(step, tt.Design("n", t1, 1e30, replace(tech, capacity=capacity)), writes=False).t_summed
                return base / new

            fit_ctx = bisect(lambda ctx: decode_step(m, ctx, 16).kv_footprint_bytes >= cap, 1.0, 1e9)
            peak = max(gain(fit_ctx * f, cap) for f in (0.5, 0.9, 1.0, 1.1, 2.0))
            worst_peak = max(worst_peak, rel(peak, gain(fit_ctx, cap)))
            found = bisect(lambda cc: gain(bisect(lambda ctx: decode_step(m, ctx, 16).kv_footprint_bytes >= cc, 1.0, 1e9), cc) >= 1.2,
                           1e6, 1e13, rel_tol=1e-7)
            worst_cap = max(worst_cap, rel(found, cap))
    out.append(Check("independent", "on-chip capacity for a gain of 1.2 (3D SRAM, IGZO, SOT-MRAM), by bisection",
                     worst_cap < BISECT_TOL, f"largest difference {worst_cap:.1e}"))
    out.append(Check("independent", "the gain is largest where the KV just fits on chip", worst_peak < BISECT_TOL,
                     f"largest gain off that context above it by {worst_peak:.1e}"))

    # hot-KV share for a gain of 1.2 (dense reads)
    worst = 0.0
    hot = ideal(tt.on_chip_tier("sram-3d", capacity=GiB))
    for name in models:
        m = ZOO[name]
        n = weight_chip_count(m) or 8
        step = decode_step(m, 131072, 16)
        tr = tf.traffic(m, 131072, 16)
        q = hot.read_bandwidth / t1.read_bandwidth
        h = tf.hot_kv_share_for_gain(1.2, tr.rho_kv, tr.rho_rec, q)
        if h is None or tr.kv_window_stored:
            continue
        none = tt.evaluate_three_tier(step, tt.Design("n", t1, 1e30, n_chips=n), writes=False).t_summed

        def g_of(cap: float) -> float:
            d = tt.Design("h", t1, 1e30, replace(hot, capacity=cap / n), n_chips=n)
            return none / tt.evaluate_three_tier(step, d, tt.HOT_KV, writes=False).t_summed

        found = bisect(lambda cap: g_of(cap) >= 1.2, 1.0, tr.kv_stored)
        worst = max(worst, rel(found / tr.kv_stored, h))
    out.append(Check("independent", "hot-KV share of the reads for a gain of 1.2, by bisection", worst < BISECT_TOL,
                     f"largest difference {worst:.1e}"))

    # capacity wall with a tier 2
    worst, parts = 0.0, []
    for name in models:
        m = ZOO[name]
        n = weight_chip_count(m) or 8
        for b in (16, 128):
            wall = tf.capacity_wall(m, b, t1.capacity + lp.capacity, n)
            if wall in (None, 0.0):
                continue
            d = tt.Design("d", t1, 1e30, None, lp, n_chips=n)
            found = bisect(lambda ctx: not tt.evaluate_three_tier(decode_step(m, ctx, b), d, tt.COLD_KV, writes=False).feasible,
                           1.0, 1e9, rel_tol=1e-9)
            worst = max(worst, rel(found, wall))
    out.append(Check("independent", "capacity wall with four LPDDR5X packages, by bisection on the model's feasibility",
                     worst < BISECT_TOL, f"largest difference {worst:.1e}"))

    # refresh of gain cells
    bad = total = 0
    for name in ("Llama-3-8B", "Gemma-3-27B", "Qwen3-Next-80B-A3B"):
        m = ZOO[name]
        for key in ("edram-os", "edram-si"):
            t0 = tt.on_chip_tier(key, capacity=GiB)
            for lout in (256, 4096, 16384, 262144):
                for b in (1, 64):
                    step = decode_step(m, 32768, b, output_tokens=lout)
                    d = tt.Design("d", tt.main_tier(BASELINE_HBM), BASELINE.peak_flops, t0)
                    r = tt.evaluate_three_tier(step, d, tt.HOT_KV)
                    e = tt.three_tier_energy(r, d)
                    held = [ld for ld in r.loads if ld.tier == 0]
                    expect = not all(tf.refresh_skipped(ld.lifetime_steps, r.t_summed, t0.retention_s) for ld in held) if held else True
                    bad += e.refreshed[0] != expect
                    total += 1
    out.append(Check("independent", "refresh of gain cells against lifetime x step time <= retention", bad == 0,
                     f"{total - bad} of {total} decisions agree"))
    return out


# --- report ----------------------------------------------------------------------------------------------------------


MAP_CONTEXTS = (8192, 131072, 262144)
MAP_BATCHES = (1, 64, 256)


def _same_design(a: dict | None, b: dict | None) -> bool:
    if (a is None) != (b is None):
        return False
    if a is None:
        return True
    keys = ("kv_format", "sparsity_budget", "sram_mib", "hbm_generation", "hbm_stacks", "interventions", "limiter",
            "energy_dominant", "feasible")
    nums = ("throughput", "energy_per_token_mj", "added_area_mm2", "area_charged_mm2", "power_w")
    return all(a[k] == b[k] for k in keys) and all(rel(a[k], b[k]) <= TOL for k in nums)


def map_checks(models: list[str]) -> list[Check]:
    from kvroofline.dse import phase2 as p2, phase3 as p3
    from kvroofline.dse.maps import Constraints, Selection
    from kvroofline.dse.select import RANKINGS, best_under_budget, rank_key

    names = [m for m in models if m in p3.REFERENCE] or [p3.REFERENCE[0]]
    sels = tuple(Selection(r, q) for r in RANKINGS for q in (False, True))
    legacy = replace(p3.Phase3Grid(legacy=True), contexts=MAP_CONTEXTS, batches=MAP_BATCHES)
    new = p3.run_maps(tuple(names), sels, legacy, log=lambda *_: None)
    total = bad = 0
    for name in names:
        old = p2.model_maps(ZOO[name], sels, replace(p2.PHASE2_GRID, contexts=MAP_CONTEXTS, batches=MAP_BATCHES))
        for (set_name, chips), by_sel in old.items():
            for s, m in by_sel.items():
                m3 = new[name].maps[(set_name, chips, "all")][s]
                for k, c in m.cells.items():
                    d = m3.cells[k]
                    total += 1
                    fields = lambda x: (x.winner, x.reason, x.binding, x.needed_to_fit, x.lifting_reaches_target, x.label())  # noqa: E731
                    if fields(c) != fields(d) or not all(_same_design(a, b) for a, b in
                                                          ((c.design, d.design), (c.combined, d.combined), (c.baseline, d.baseline))):
                        bad += 1
    out = [Check("maps", "the Phase 3 driver with the Phase 2 accounting reproduces the Phase 2 maps", bad == 0 and total > 0,
                 f"{total - bad} of {total} cells identical ({', '.join(names)}; 3 constraint sets, 3 rankings, both ranges)")]

    # the selector against brute force with kvroofline.dse.select on Phase 3 workloads
    grid = p3.Phase3Grid()
    picks = bad = 0
    for name, c, b in (("Llama-3-8B", 65536, 16), ("Qwen3-30B-A3B", 262144, 64), ("DeepSeek-V3", 32768, 16)):
        if name not in names:
            continue
        rows = p3.sweep_workload3(ZOO[name], c, b, grid)
        table = p3._Table(rows)
        base = p3.baseline_row(ZOO[name], c, b, grid)
        for set_name, gens in p2.CONSTRAINT_SETS.items():
            for budget in (100.0, float("inf")):
                cons = Constraints(area_budget_mm2=budget, hbm_generations=gens)
                w = p3._Workload3(ZOO[name], c, b, cons, grid, p3.CLASSES3, table, base)
                allowed = [r for r in rows if r["hbm_generation"] in gens and r["stacks_used"] <= cons.max_stacks
                           and (not r["downgrade"] or r["hbm_bw_tbs"] < BASELINE.hbm_bandwidth / 1e12)]
                for s in sels:
                    got = w.pick(cons, s)
                    ref = {k: best_under_budget(allowed, budget, (k,), cons.admits_below_baseline, s.ranking, s.published_range)
                           for k in p3.CLASSES3}
                    combined = best_under_budget(allowed, budget, p3.CLASSES3, cons.admits_below_baseline, s.ranking, s.published_range)
                    singles = {k: r for k, r in ref.items() if r is not None}
                    if singles:
                        win = max(singles, key=lambda k: rank_key(singles[k], s.ranking))
                        want = ("baseline" if singles[win]["interventions"] == "none" else win, singles[win], combined)
                    else:
                        want = None if combined is None else ("combined", combined, combined)
                    picks += 1
                    if (got is None) != (want is None) or (got is not None and (got[0] != want[0] or got[1] is not want[1] or got[2] is not want[2])):
                        bad += 1
    if picks:
        out.append(Check("maps", "the Phase 3 selector against the reference selection, every class", bad == 0,
                         f"{picks - bad} of {picks} selections identical (3 workloads, 3 constraint sets, area 100 mm² and unlimited)"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(PHASE2_MODELS), choices=PHASE2_MODELS, metavar="MODEL")
    parser.add_argument("--check", action="store_true", help="exit with status 1 if any check fails")
    args = parser.parse_args(argv)
    checks = limiting_cases(args.models)
    tr_checks, corr_lines = transcription(args.models)
    checks += tr_checks + independent(args.models) + map_checks(args.models)
    section = None
    for c in checks:
        if c.section != section:
            section = c.section
            print(f"\n== {section}")
        print(f"  [{'pass' if c.passed else 'FAIL'}] {c.name}: {c.detail}")
    print("\n== corrections (model against the closed forms on the same grid)")
    print("\n".join(corr_lines))
    failed = [c for c in checks if not c.passed]
    print(f"\n{len(checks) - len(failed)} of {len(checks)} checks pass")
    return 1 if failed and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
