"""Worked configuration: one memory configuration per regime and constraint set (Phase 5 plan, Section 2.5).

Run from the repository root:

    python -m kvroofline.dse.worked_config --jobs 14
    python -m kvroofline.dse.worked_config --models Llama-3-8B --contexts 4096 32768 131072 --batches 16

Scope: the Phase 3 grid, the reference models at every chip count of `chip_counts`, the three constraint sets of Phase 2 (each with the
default area budget, six stacks and no power cap) and the six selections (three rankings, with and without the published-range restriction).

Configuration (`Config`): everything fixed in hardware: on-chip tier (technology, MiB), HBM generation and stack count, capacity tier
(technology, units, or none) and the support bit for quantized KV formats (the dequantizer, one area constant of `phase3._area`). Inside a
configuration each workload chooses its placement (uniform, hot-KV, cold-KV, expert offload), KV format and sparse-read budget: a BF16 row
belongs to both values of the bit, a quantized row only to "quantized supported". The best row of a workload on a configuration is the one that
ranks highest by `kvroofline.dse.select.rank_key`; sparse reads of BF16 KV and the hot-KV placement are therefore also available to the
baseline configuration, whose best row can beat the dense baseline design.

Filters. Per configuration (a mask per constraint set, the rules of `phase3._Workload3.pick`): generation allowed, HBM stacks plus on-package
capacity units within the stack limit, charged area (on-chip, extra sites, dequantizer if the bit is set) within the budget, and the downgrade
rule (planar SRAM below the baseline's never competes; HBM bandwidth below the baseline's only if `Constraints.admits_below_baseline`).
Per row: `feasible`, and `published_range in IN_RANGE` for the in-range selections. The configurations that no constraint set admits are
dropped before the sweep (the 100 mm² budget removes the largest on-chip tiers; below-baseline HBM follows from the rule above).

Capacity tiers. The Phase 3 grid has offload rows only with the baseline SRAM on chip and only for workloads whose step overflows the main
tier. A capacity configuration (baseline SRAM, HBM h, tier X) therefore uses, per workload, the offload rows with (h, X) and the plain
baseline-SRAM rows with HBM h (uniform and hot-KV placement) to which the static energy of the tier is added: the step time is unchanged
(nothing is offloaded), so energy per token grows by static_w * n_chips / throughput (`capacity_static_mj`), as in `three_tier_energy`
(static power times step time, paid by every chip; no capacity tier is refresh-only). The EDP is recomputed from the adjusted energy.
Configurations with an on-chip tier other than the baseline's planar SRAM and a capacity tier are not in the grid and are excluded.

Best design and loss. The best design of a workload under a constraint set and selection is the best combined design (`combined` of `pick`
with all classes), the best row over the configurations the set admits. The loss of a configuration is its metric against that design's,
oriented so that loss >= 1 (throughput: best / config; energy and EDP: config / best); it is infinite if the workload has no feasible row
there. Workloads with no design under the selection are listed (`worked_config_listed.csv`), not counted.

Regime of a workload: that of the direction check (`regime_config.check_map`): traffic ratio rho of the closed forms, capacity-bound if the
baseline row of the Phase 3 sweep is infeasible, KV-traffic-bound if rho >= 1, else weight-traffic-bound. `regime_config.workload_regime`
takes "fits" from the closed forms instead; the workloads on which the two differ are counted (`regime_mismatch` in the listing).

Choice per group (unit = model and chip count; regime; constraint set; selection):

    weight- and KV-traffic-bound   smallest worst-case loss over the counted workloads; configurations with an infinite loss on any counted
                                   workload are ineligible
    capacity-bound                 most counted workloads fit (finite loss), then smallest worst loss among those that fit; the fit share
                                   is reported (a tier that fits most may be slow: see the speed columns)

Ties: worst loss within the near-tie margin of the lowest (`regime_config.NEAR_TIE`, 2%, the margin of the direction check: differences
below it are below the resolution of the model), then median loss, then geometric-mean energy per token over the workloads (each stage keeps
the configurations within the margin of the lowest value among those left), then charged area (smaller), then the order of the configuration list. Shared across models: per regime, one configuration
over all models, each at the chip count that holds its weights (`weight_chip_count`), with the added loss over each model's own choice (shared
worst loss on the model's workloads against the model's own worst loss). Shared across regimes: per unit, one configuration over the
three regimes (infinite loss on a weight- or KV-traffic-bound workload makes it ineligible; then most capacity-bound workloads fit, then
minimax), with the added loss over the per-regime choices.

Direction agreement: the first intervention of each workload's context interval under the ranking (below the decision boundary higher HBM
bandwidth, above it KV compression, from `regime_config.closed_forms`; capacity-bound: compression if a design of the classes without a
capacity tier or on-chip tier exists, else the capacity tier). A configuration contains HBM if its bandwidth is the largest the set allows
(under the energy ranking: if its generation is the newest the set allows, since only the energy per bit counts; T7 of the plan),
compression if the quantized bit is set, the capacity intervention if it has a capacity tier. One configuration can contain both HBM and
compression, so the agreement under the throughput ranking is high by construction.

Capacity-tier frontier (`worked_config_capacity_frontier.csv`): for each capacity-bound group (per unit, and shared across models), constraint
set and selection, one row per capacity option of the grid and for "none": the best configuration containing that option by the rule above
(most workloads fit, then minimax with the margins, then area), its fit count, losses, the workloads it does not fit and the workloads that only
this option fits. The fit-first choice is marked; it is the row of its own option.

Calibrated case (`--efficiency calibrated|low|high`, default nominal): the grid sets one efficiency per traffic class
(`Phase3Grid.efficiency`, `kvroofline.memory.efficiency`), so every row, the static energy of a capacity tier included, is at the longer step
time, and the direction agreement uses the closed forms at the same efficiencies. The regime of a workload stays defined on the byte ratio.

Output, in `--out` (default results/phase5, or results/phase5/<case> for a calibrated case): `worked_config.csv` (per model groups), `worked_config_shared_models.csv`,
`worked_config_shared_regimes.csv`, `worked_config_capacity_frontier.csv`, `worked_config_losses.csv` (loss of every workload under each chosen configuration) and
`worked_config_listed.csv` (excluded workloads and why).
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

from kvroofline.cost.energy import MiB
from kvroofline.dse import phase3
from kvroofline.dse import regime_config as rc
from kvroofline.dse.maps import Constraints
from kvroofline.dse.phase2 import CONSTRAINT_SETS, chip_counts, weight_chip_count
from kvroofline.dse.select import IN_RANGE, RANKINGS, edp, rank_key
from kvroofline.memory.efficiency import EFFICIENCY_CASES
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.kv_formats import BF16, FP8
from kvroofline.workload.model_zoo import ZOO

INF, NAN = math.inf, math.nan
TOL = rc.NEAR_TIE  # relative margin of the tie-breaks (2%)
BASE_MIB = BASELINE.sram_capacity / MiB
P2_CLASSES = frozenset(phase3.PHASE2_CLASSES)
SELECTIONS = rc.SELECTIONS
REGIMES = rc.REGIMES
CAPACITY = rc.CAPACITY
LOSS_ORIENTATION = {"throughput": True, "energy": False, "edp": False}  # True: higher metric is better


class Config(NamedTuple):
    on_chip: str
    on_chip_mib: float
    hbm_generation: str
    hbm_stacks: int
    capacity_key: str  # "" for none
    capacity_units: int
    quantized: bool  # the hardware supports quantized KV formats

    def short(self) -> str:
        cap = f"{self.capacity_key}x{self.capacity_units}" if self.capacity_key else "-"
        return f"{self.on_chip}{self.on_chip_mib:g}/{self.hbm_generation}x{self.hbm_stacks}/{cap}/{'q' if self.quantized else 'bf16'}"


@dataclass
class ConfigSpace:
    """The candidate configurations and their fixed properties (parallel lists indexed by configuration number)."""

    configs: list[Config] = field(default_factory=list)
    area: list[float] = field(default_factory=list)  # charged mm² per chip
    stacks_used: list[int] = field(default_factory=list)
    hbm_bw: list[float] = field(default_factory=list)  # TB/s
    down: list[bool] = field(default_factory=list)
    below: list[bool] = field(default_factory=list)
    index: dict = field(default_factory=dict)
    static_w: dict = field(default_factory=dict)  # (capacity key, units) -> W of the whole tier per chip
    cap_by_hbm: dict = field(default_factory=lambda: defaultdict(list))  # (generation, stacks) -> [(capacity key, units)]

    def eligible(self, c: Constraints) -> list[int]:
        """Configurations the constraints admit (the config-level filters of `phase3._Workload3.pick`)."""
        gens, below_ok = set(c.hbm_generations), c.admits_below_baseline
        return [i for i, cfg in enumerate(self.configs)
                if cfg.hbm_generation in gens and self.stacks_used[i] <= c.max_stacks and self.area[i] <= c.area_budget_mm2
                and not (self.down[i] and not (self.below[i] and below_ok))]


def constraint_objects(sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS) -> dict[str, Constraints]:
    return {name: Constraints(hbm_generations=gens) for name, gens in sets.items()}


def build_space(grid: phase3.Phase3Grid, sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS) -> ConfigSpace:
    """Configurations of the grid admitted by at least one constraint set."""
    if grid.legacy:
        raise ValueError("the worked configuration needs the Phase 3 grid, not the legacy one")
    plain, offload = phase3._options(grid, 1, BASELINE.peak_flops)
    bases = {}
    for opt in (*plain, *offload):
        bases.setdefault((opt.on_chip_key, opt.on_chip_mib, opt.hbm.generation.name, opt.hbm.stacks, opt.capacity_key or "", opt.capacity_units), opt)
    cons = list(constraint_objects(sets).values())
    space = ConfigSpace()
    for base, opt in bases.items():
        used = opt.hbm.stacks + (opt.capacity_units if opt.capacity_key in phase3.ON_PACKAGE else 0)
        down = (opt.on_chip_key == "sram" and opt.on_chip_mib < BASE_MIB) or opt.hbm.bandwidth < BASELINE.hbm_bandwidth
        below = opt.hbm.bandwidth / 1e12 < BASELINE.hbm_bandwidth / 1e12
        for q, fmt in ((False, BF16), (True, FP8)):
            area = phase3._area(fmt, opt, grid)[1]
            if not any(opt.hbm.generation.name in c.hbm_generations and used <= c.max_stacks and area <= c.area_budget_mm2
                       and not (down and not (below and c.admits_below_baseline)) for c in cons):
                continue
            space.index[(*base, q)] = len(space.configs)
            space.configs.append(Config(*base, q))
            space.area.append(area)
            space.stacks_used.append(used)
            space.hbm_bw.append(opt.hbm.bandwidth / 1e12)
            space.down.append(down)
            space.below.append(below)
        if opt.capacity_key:
            if (opt.capacity_key, opt.capacity_units) not in space.static_w:
                space.static_w[(opt.capacity_key, opt.capacity_units)] = phase3._capacity(grid, opt.capacity_key, opt.capacity_units).static_w
            pair = (opt.capacity_key, opt.capacity_units)
            if pair not in space.cap_by_hbm[(opt.hbm.generation.name, opt.hbm.stacks)]:
                space.cap_by_hbm[(opt.hbm.generation.name, opt.hbm.stacks)].append(pair)
    return space


def capacity_static_mj(row: dict, static_w: float) -> float:
    """Energy per token (mJ) of a plain row once a capacity tier of `static_w` W per chip is attached: the step time is unchanged, so the
    tier adds static_w * n_chips * t_step / tokens, with tokens = throughput * t_step."""
    return row["energy_per_token_mj"] + static_w * row["n_chips"] * 1e3 / row["throughput"]


def _value(row: dict, ranking: str) -> float:
    return row["throughput"] if ranking == "throughput" else row["energy_per_token_mj"] if ranking == "energy" else edp(row)


# --- per workload ---------------------------------------------------------------------------------------------------


@dataclass
class WorkloadData:
    """Best metric and energy per configuration, for each of the six selections, of one workload."""

    model: str
    n_chips: int
    context: int
    batch: int
    regime: str  # as the direction check
    regime_closed: str  # `regime_config.workload_regime`
    metric: list  # per selection: array('d') over configurations, NaN where the configuration has no feasible row
    energy: list
    p2: list  # per selection: bytearray, 1 where a design of the Phase 2 classes (no capacity or on-chip tier) exists on the plain configuration
    first: dict  # (constraint set, selection index) -> "hbm" or "kv" (closed forms of step 1)

    @property
    def key(self) -> tuple:
        return (self.model, self.n_chips, self.context, self.batch)


def workload_data(model: str, context: int, batch: int, n_chips: int, grid: phase3.Phase3Grid, space: ConfigSpace,
                  sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS, row_filter=None) -> WorkloadData:
    """One pass over the rows of `sweep_workload3`. `row_filter` (row -> bool) restricts the per-workload choices (checks)."""
    m = ZOO[model]
    rows = phase3.sweep_workload3(m, context, batch, grid, n_chips)
    base_feasible = next(r["feasible"] for r in rows if r["interventions"] == "none")
    cf = rc.closed_forms(model, context, batch, n_chips, next(iter(sets)), grid.efficiency)
    regime = rc.regime(cf.rho, base_feasible)
    quantized = {f.name: f.is_quantized for f in grid.kv_formats}
    n, c_count = len(SELECTIONS), len(space.configs)
    best_key = [[None] * c_count for _ in range(n)]
    best_row = [[None] * c_count for _ in range(n)]
    p2 = [bytearray(c_count) for _ in range(n)]
    p2_cache: dict[str, bool] = {}
    ranked = [(i, s.ranking, s.published_range) for i, s in enumerate(SELECTIONS)]

    def offer(i: int, row: dict, inr: bool, keys: dict) -> None:
        for s, ranking, rng in ranked:
            if rng and not inr:
                continue
            k = keys[ranking]
            cur = best_key[s][i]
            if cur is None or k > cur:
                best_key[s][i], best_row[s][i] = k, row

    for r in rows:
        if not r["feasible"] or (row_filter is not None and not row_filter(r)):
            continue
        base = (r["on_chip"], r["sram_mib"], r["hbm_generation"], r["hbm_stacks"], r["capacity_tier"], r["capacity_units"])
        qs = (True,) if quantized[r["kv_format"]] else (False, True)
        inr = r["published_range"] in IN_RANGE
        keys = {ranking: rank_key(r, ranking) for ranking in RANKINGS}
        iv = r["interventions"]
        if iv not in p2_cache:
            p2_cache[iv] = iv == "none" or set(iv.split("+")) <= P2_CLASSES
        for q in qs:
            i = space.index.get((*base, q))
            if i is None:
                continue
            offer(i, r, inr, keys)
            if base[4] == "" and p2_cache[iv]:
                for s, _, rng in ranked:
                    if inr or not rng:
                        p2[s][i] = 1
        if base[4] == "" and base[0] == "sram" and base[1] == BASE_MIB:
            for cap, units in space.cap_by_hbm.get((base[2], base[3]), ()):
                idx = [i for q in qs if (i := space.index.get((base[0], base[1], base[2], base[3], cap, units, q))) is not None]
                if idx:
                    adj = {**r, "energy_per_token_mj": capacity_static_mj(r, space.static_w[(cap, units)])}
                    akeys = {ranking: rank_key(adj, ranking) for ranking in RANKINGS}
                    for i in idx:
                        offer(i, adj, inr, akeys)
    metric, energy = [], []
    for s, ranking, _ in ranked:
        mv, ev = array("d", [NAN]) * c_count, array("d", [NAN]) * c_count
        for i, row in enumerate(best_row[s]):
            if row is not None:
                mv[i], ev[i] = _value(row, ranking), row["energy_per_token_mj"]
        metric.append(mv)
        energy.append(ev)
    first = {}
    for set_name in sets:
        pred = rc.closed_forms(model, context, batch, n_chips, set_name, grid.efficiency).predictions
        for s, sel in enumerate(SELECTIONS):
            first[(set_name, s)] = pred[sel.ranking][int(sel.published_range)].switch
    return WorkloadData(model, n_chips, context, batch, regime, rc.workload_regime(model, context, batch, n_chips), metric, energy, p2, first)


def _job(args) -> WorkloadData:
    model, context, batch, n_chips, grid = args
    return workload_data(model, context, batch, n_chips, grid, build_space(grid))


def collect(models: tuple[str, ...], grid: phase3.Phase3Grid, jobs: int = 1, log=print) -> tuple[ConfigSpace, list[WorkloadData]]:
    work = [(name, context, batch, n, replace(grid, models=())) for name in models for n in chip_counts(ZOO[name], grid.bytes_per_weight)
            for context in grid.contexts for batch in grid.batches]
    space = build_space(grid)
    start = time.perf_counter()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            out = []
            for k, d in enumerate(ex.map(_job, work, chunksize=1)):
                out.append(d)
                if (k + 1) % 20 == 0:
                    log(f"  {k + 1}/{len(work)} workloads, {time.perf_counter() - start:.0f} s")
    else:
        out = [workload_data(name, context, batch, n, grid, space) for name, context, batch, n, _ in work]
    return space, out


# --- losses and choice ----------------------------------------------------------------------------------------------


@dataclass
class Item:
    """One workload under one constraint set and selection."""

    data: WorkloadData
    s: int
    best: float | None  # metric of the best combined design; None: no design
    loss: array | None  # over configurations: >= 1, infinite where ineligible or without a feasible row
    first: str | None = None  # first intervention of the workload's context interval

    @property
    def regime(self) -> str:
        return self.data.regime


def make_items(datas: list[WorkloadData], space: ConfigSpace, set_name: str, elig: list[int], s: int) -> list[Item]:
    higher = LOSS_ORIENTATION[SELECTIONS[s].ranking]
    items = []
    for d in datas:
        mv = d.metric[s]
        vals = [mv[c] for c in elig if mv[c] == mv[c]]
        if not vals:
            items.append(Item(d, s, None, None))
            continue
        best = max(vals) if higher else min(vals)
        loss = array("d", [INF]) * len(space.configs)
        for c in elig:
            v = mv[c]
            if v == v:
                loss[c] = best / v if higher else v / best
        if d.regime == CAPACITY:
            first = "kv" if any(d.p2[s][c] for c in elig) else "capacity"
        else:
            first = d.first[(set_name, s)]
        items.append(Item(d, s, best, loss, first))
    return items


class Choice(NamedTuple):
    config: int
    fit: int  # counted workloads with a finite loss
    counted: int
    worst: float
    median: float
    worst_item: Item


def choose(items: list[Item], space: ConfigSpace, elig: list[int]) -> Choice | None:
    """The configuration of the module docstring for the counted `items`; None if there is none (no items, or no eligible configuration)."""
    if not items:
        return None
    stats = []
    for c in elig:
        worst, fit, ok = 0.0, 0, True
        for it in items:
            loss = it.loss[c]
            if loss == INF:
                if it.regime != CAPACITY:
                    ok = False
                    break
            else:
                fit += 1
                if loss > worst:
                    worst = loss
        if ok and fit:
            stats.append((c, fit, worst))
    if not stats:
        return None
    top = max(f for _, f, _ in stats)
    stats = [x for x in stats if x[1] == top]
    w0 = min(w for *_, w in stats)
    cands = [x[0] for x in stats if x[2] <= w0 * (1 + TOL)]

    def finite(c):
        return [it for it in items if it.loss[c] < INF]

    def tied(cs, value):
        v = {c: value(c) for c in cs}
        low = min(v.values())
        return [c for c in cs if v[c] <= low * (1 + TOL)]

    median = lambda c: statistics.median(it.loss[c] for it in finite(c))  # noqa: E731
    geomean = lambda c: math.exp(statistics.fmean(math.log(it.data.energy[it.s][c]) for it in finite(c)))  # noqa: E731
    cands = tied(cands, median)
    cands = tied(cands, geomean)
    a0 = min(space.area[c] for c in cands)
    c = min(c for c in cands if space.area[c] <= a0 + 1e-9)
    fin = finite(c)
    worst_item = max(fin, key=lambda it: it.loss[c])
    return Choice(c, len(fin), len(items), worst_item.loss[c], median(c), worst_item)


def stats_on(items: list[Item], c: int) -> tuple[int, float | None, float | None]:
    """(fit count, worst loss, median loss) of configuration `c` on `items`."""
    fin = [it.loss[c] for it in items if it.loss[c] < INF]
    return len(fin), (max(fin) if fin else None), (statistics.median(fin) if fin else None)


# --- groups ---------------------------------------------------------------------------------------------------------


def _unit_label(d: WorkloadData) -> tuple[str, int]:
    return d.model, d.n_chips


def _config_cols(space: ConfigSpace, c: int | None) -> dict:
    if c is None:
        return {k: None for k in ("on_chip", "on_chip_mib", "hbm_generation", "hbm_stacks", "hbm_bw_tbs", "capacity_tier", "capacity_units",
                                  "quantized_kv", "area_charged_mm2", "config")}
    cfg = space.configs[c]
    return {"on_chip": cfg.on_chip, "on_chip_mib": cfg.on_chip_mib, "hbm_generation": cfg.hbm_generation, "hbm_stacks": cfg.hbm_stacks,
            "hbm_bw_tbs": space.hbm_bw[c], "capacity_tier": cfg.capacity_key, "capacity_units": cfg.capacity_units, "quantized_kv": cfg.quantized,
            "area_charged_mm2": space.area[c], "config": cfg.short()}


def _contains(space: ConfigSpace, c: int, first: str, max_bw: float, ranking: str) -> bool:
    cfg = space.configs[c]
    if first == "hbm":
        if ranking == "energy":  # T7: only the generation's energy per bit counts, not the stack count
            newest = {space.configs[k].hbm_generation for k in range(len(space.configs)) if space.hbm_bw[k] >= max_bw * (1 - 1e-9)}
            return cfg.hbm_generation in newest
        return space.hbm_bw[c] >= max_bw * (1 - 1e-9)
    return cfg.quantized if first == "kv" else bool(cfg.capacity_key)


def _agreement(space, items: list[Item], c: int | None, max_bw: float) -> dict:
    if c is None or not items:
        return {"agree": None, "agree_share": None, "first_interventions": None}
    agree = sum(_contains(space, c, it.first, max_bw, SELECTIONS[it.s].ranking) for it in items)
    firsts = Counter(it.first for it in items)
    return {"agree": agree, "agree_share": agree / len(items), "first_interventions": ", ".join(f"{k} {v}" for k, v in sorted(firsts.items()))}


def _speed(items: list[Item], c: int | None) -> float | None:
    """Median throughput of the configuration over the workloads that fit (throughput ranking only; the other metrics are not throughputs)."""
    if c is None or SELECTIONS[items[0].s].ranking != "throughput":
        return None
    v = [it.data.metric[it.s][c] for it in items if it.loss[c] < INF]
    return statistics.median(v) if v else None


def _group_row(space, items, ch: Choice | None, listed: int, max_bw: float) -> dict:
    c = None if ch is None else ch.config
    return {**_config_cols(space, c),
            "worst_loss": None if ch is None else ch.worst, "median_loss": None if ch is None else ch.median,
            "worst_workload": None if ch is None else f"{ch.worst_item.data.model} {ch.worst_item.data.context}@{ch.worst_item.data.batch}",
            "counted": len(items), "listed": listed, "fit": None if ch is None else ch.fit,
            "fit_share": None if ch is None or not items else ch.fit / len(items),
            "median_tok_s_throughput": _speed(items, c), **_agreement(space, items, c, max_bw),
            "note": "" if ch is not None or not items else "no configuration is eligible"}


@dataclass
class Results:
    space: ConfigSpace
    items: dict = field(default_factory=dict)  # (set, selection index) -> list[Item]
    own: dict = field(default_factory=dict)  # (model, n_chips, set, s, regime) -> Choice | None
    shared_models: dict = field(default_factory=dict)  # (set, s, regime) -> Choice | None
    shared_regimes: dict = field(default_factory=dict)  # (model, n_chips, set, s) -> Choice | None
    per_model: list = field(default_factory=list)
    models_rows: list = field(default_factory=list)
    regimes_rows: list = field(default_factory=list)
    frontier: list = field(default_factory=list)
    frontier_choice: dict = field(default_factory=dict)  # (group, model, n_chips, set, s) -> {capacity option: Choice | None}
    losses: list = field(default_factory=list)
    listed: list = field(default_factory=list)


def _scope(s: int) -> str:
    return rc.SCOPES[SELECTIONS[s].published_range]


def _add_losses(res: Results, scope: str, set_name: str, items: list[Item], ch: Choice | None) -> None:
    if ch is None:
        return
    space, c = res.space, ch.config
    for it in items:
        d = it.data
        res.losses.append({"model": d.model, "n_chips": d.n_chips, "constraint_set": set_name, "ranking": SELECTIONS[it.s].ranking,
                           "scope": _scope(it.s), "context": d.context, "batch": d.batch, "regime": d.regime, "config_scope": scope,
                           "config": space.configs[c].short(), "metric": d.metric[it.s][c], "metric_best": it.best,
                           "loss": it.loss[c], "energy_per_token_mj": d.energy[it.s][c]})


def _wl(it: Item) -> str:
    d = it.data
    return f"{d.model}/{d.n_chips}/{d.context}/{d.batch}"


def _frontier(res: Results, grid: phase3.Phase3Grid, group: str, model: str, n: int | None, set_name: str, s: int, items: list[Item],
              elig: list[int], fit_first: Choice | None, max_bw: float) -> None:
    """One row per capacity option (and "none") for the capacity-bound `items`: the best configuration containing the option."""
    if not items:
        return
    space = res.space
    first = None if fit_first is None else (space.configs[fit_first.config].capacity_key, space.configs[fit_first.config].capacity_units)
    options = [("", 0), *grid.capacity]
    choices, fitted = {}, {}
    for opt in options:
        cand = [c for c in elig if (space.configs[c].capacity_key, space.configs[c].capacity_units) == opt]
        ch = choose(items, space, cand) if cand else None
        choices[opt] = ch
        fitted[opt] = set() if ch is None else {_wl(it) for it in items if it.loss[ch.config] < INF}
    res.frontier_choice[(group, model, n, set_name, s)] = choices
    tech = {k: set().union(*(fitted[o] for o in options if o[0] == k)) for k in {o[0] for o in options}}
    for opt in options:
        ch = choices[opt]
        c = None if ch is None else ch.config
        others = set().union(*(fitted[o] for o in options if o != opt))
        row = {"group": group, "model": model, "n_chips": n, "constraint_set": set_name, "ranking": SELECTIONS[s].ranking, "scope": _scope(s),
               "capacity_option": f"{opt[0]} x{opt[1]}" if opt[0] else "none", "fit_first": opt == first, "capacity_technology": opt[0] or "none", **_config_cols(space, c),
               "fit": len(fitted[opt]), "counted": len(items), "fit_share": len(fitted[opt]) / len(items),
               "worst_loss": None if ch is None else ch.worst, "median_loss": None if ch is None else ch.median,
               "worst_workload": None if ch is None else f"{ch.worst_item.data.model} {ch.worst_item.data.context}@{ch.worst_item.data.batch}",
               "median_tok_s_throughput": _speed(items, c),
               "not_fit": ";".join(_wl(it) for it in items if c is None or it.loss[c] == INF),
               "only_this_option": ";".join(sorted(fitted[opt] - others)),
               "only_this_technology": ";".join(sorted(tech[opt[0]] - set().union(*(v for k, v in tech.items() if k != opt[0])))),
               "note": "" if cand_exists(space, elig, opt) else "no configuration admitted by the constraint set"}
        res.frontier.append(row)


def cand_exists(space: ConfigSpace, elig: list[int], opt: tuple) -> bool:
    return any((space.configs[c].capacity_key, space.configs[c].capacity_units) == opt for c in elig)


def solve(datas: list[WorkloadData], space: ConfigSpace, grid: phase3.Phase3Grid, sets: dict[str, tuple[str, ...]] = CONSTRAINT_SETS) -> Results:
    res = Results(space)
    cons = constraint_objects(sets)
    units = sorted({_unit_label(d) for d in datas})
    shared_units = {(name, weight_chip_count(ZOO[name], grid.bytes_per_weight)) for name in {d.model for d in datas}}
    for set_name, c in cons.items():
        elig = space.eligible(c)
        max_bw = max(h.bandwidth / 1e12 for h in grid.hbm_configs if h.generation.name in c.hbm_generations and h.stacks <= c.max_stacks)
        for s, sel in enumerate(SELECTIONS):
            all_items = make_items(datas, space, set_name, elig, s)
            res.items[(set_name, s)] = all_items
            scope = _scope(s)
            # workloads without a design
            for it in all_items:
                if it.best is None:
                    d = it.data
                    unrestricted = sel.published_range and any(d.metric[s - 1][i] == d.metric[s - 1][i] for i in elig)
                    reason = "none within the published range" if unrestricted else "no feasible design under the constraint set"
                    res.listed.append({"model": d.model, "n_chips": d.n_chips, "constraint_set": set_name, "ranking": sel.ranking, "scope": scope,
                                       "context": d.context, "batch": d.batch, "regime": d.regime, "reason": reason,
                                       "regime_mismatch": d.regime != d.regime_closed})
            counted = [it for it in all_items if it.best is not None]
            listed_by = Counter((it.data.model, it.data.n_chips, it.data.regime) for it in all_items if it.best is None)
            # per model
            for model, n in units:
                for regime in REGIMES:
                    its = [it for it in counted if (it.data.model, it.data.n_chips, it.data.regime) == (model, n, regime)]
                    nl = listed_by[(model, n, regime)]
                    if not its and not nl:
                        continue
                    ch = choose(its, space, elig)
                    res.own[(model, n, set_name, s, regime)] = ch
                    res.per_model.append({"model": model, "n_chips": n, "constraint_set": set_name, "ranking": sel.ranking, "scope": scope,
                                          "regime": regime, **_group_row(space, its, ch, nl, max_bw)})
                    _add_losses(res, "model", set_name, its, ch)
                    if regime == CAPACITY:
                        _frontier(res, grid, "per model", model, n, set_name, s, its, elig, ch, max_bw)
            # shared across models: each model at the chip count that holds its weights
            for regime in REGIMES:
                its = [it for it in counted if (it.data.model, it.data.n_chips) in shared_units and it.data.regime == regime]
                if not its:
                    continue
                ch = choose(its, space, elig)
                res.shared_models[(set_name, s, regime)] = ch
                _add_losses(res, "shared_models", set_name, its, ch)
                if regime == CAPACITY:
                    _frontier(res, grid, "shared across models", "(all models)", None, set_name, s, its, elig, ch, max_bw)
                base = {"constraint_set": set_name, "ranking": sel.ranking, "scope": scope, "regime": regime}
                res.models_rows.append({**base, "model": "(all models)", "n_chips": None, **_group_row(space, its, ch, 0, max_bw),
                                        "own_worst_loss": None, "added_worst_ratio": None, "added_worst": None})
                for model, n in sorted(shared_units):
                    mine = [it for it in its if it.data.model == model]
                    if not mine:
                        continue
                    own = res.own.get((model, n, set_name, s, regime))
                    fit, worst, med = stats_on(mine, ch.config) if ch else (0, None, None)
                    row = {**base, "model": model, "n_chips": n, **_config_cols(space, ch.config if ch else None), "worst_loss": worst, "median_loss": med,
                           "counted": len(mine), "fit": fit, "fit_share": fit / len(mine), "own_config": None if own is None else space.configs[own.config].short(),
                           "own_worst_loss": None if own is None else own.worst, "own_median_loss": None if own is None else own.median}
                    both = own is not None and worst is not None
                    row["added_worst_ratio"] = worst / own.worst if both else None
                    row["added_worst"] = worst - own.worst if both else None
                    res.models_rows.append(row)
            # shared across regimes, per unit
            for model, n in units:
                its = [it for it in counted if (it.data.model, it.data.n_chips) == (model, n)]
                if not its:
                    continue
                ch = choose(its, space, elig)
                res.shared_regimes[(model, n, set_name, s)] = ch
                _add_losses(res, "shared_regimes", set_name, its, ch)
                base = {"model": model, "n_chips": n, "constraint_set": set_name, "ranking": sel.ranking, "scope": scope}
                res.regimes_rows.append({**base, "regime": "(all regimes)", **_group_row(space, its, ch, sum(v for (m_, n_, _), v in listed_by.items() if (m_, n_) == (model, n)), max_bw),
                                         "own_worst_loss": None, "added_worst_ratio": None, "added_worst": None})
                for regime in REGIMES:
                    mine = [it for it in its if it.data.regime == regime]
                    if not mine:
                        continue
                    own = res.own.get((model, n, set_name, s, regime))
                    fit, worst, med = stats_on(mine, ch.config) if ch else (0, None, None)
                    row = {**base, "regime": regime, **_config_cols(space, ch.config if ch else None), "worst_loss": worst, "median_loss": med,
                           "counted": len(mine), "fit": fit, "fit_share": fit / len(mine),
                           "own_config": None if own is None else space.configs[own.config].short(),
                           "own_worst_loss": None if own is None else own.worst, "own_median_loss": None if own is None else own.median,
                           **_agreement(space, mine, ch.config if ch else None, max_bw)}
                    both = own is not None and worst is not None
                    row["added_worst_ratio"] = worst / own.worst if both else None
                    row["added_worst"] = worst - own.worst if both else None
                    res.regimes_rows.append(row)
    return res


# --- output ---------------------------------------------------------------------------------------------------------


def write_all(out: Path, res: Results) -> None:
    for name, rows in (("worked_config.csv", res.per_model), ("worked_config_shared_models.csv", res.models_rows),
                       ("worked_config_shared_regimes.csv", res.regimes_rows), ("worked_config_capacity_frontier.csv", res.frontier),
                       ("worked_config_losses.csv", res.losses),
                       ("worked_config_listed.csv", res.listed)):
        rc.write_csv(out / name, rows or [{"empty": ""}])


def _fmt(x, spec=".3f") -> str:
    return "-" if x is None else format(x, spec)


def print_summary(res: Results) -> None:
    short = {"weight-traffic-bound": "weight", "KV-traffic-bound": "KV", "capacity-bound": "capacity"}
    print("\n== Shared across models: configuration per regime, constraint set and selection ==")
    print("   worst/median loss over all workloads of the regime (fit share); added: largest ratio of the shared worst loss on a model to its own worst loss")
    for set_name in CONSTRAINT_SETS:
        for ranking in RANKINGS:
            for scope in rc.SCOPES.values():
                for regime in REGIMES:
                    rows = [r for r in res.models_rows if (r["constraint_set"], r["ranking"], r["scope"], r["regime"]) == (set_name, ranking, scope, regime)]
                    top = next((r for r in rows if r["model"] == "(all models)"), None)
                    if top is None:
                        continue
                    added = [r for r in rows if r["model"] != "(all models)" and r["added_worst_ratio"] is not None]
                    worst = max(added, key=lambda r: r["added_worst_ratio"], default=None)
                    print(f"  {set_name:12s} {ranking:10s} {scope:15s} {short[regime]:8s} {top['config'] or 'none':38s} worst {_fmt(top['worst_loss'])} "
                          f"median {_fmt(top['median_loss'])} fit {_fmt(top['fit_share'], '.0%')} n={top['counted']:3d}  added x{_fmt(worst['added_worst_ratio']) if worst else '-'}"
                          f"{' (' + worst['model'] + ')' if worst else ''}  agree {_fmt(top['agree_share'], '.0%')}")
    print("\n== Per model: distinct configurations and the largest worst loss over the models, by regime ==")
    for set_name in CONSTRAINT_SETS:
        for ranking in RANKINGS:
            for scope in rc.SCOPES.values():
                cols = []
                for regime in REGIMES:
                    rows = [r for r in res.per_model if (r["constraint_set"], r["ranking"], r["scope"], r["regime"]) == (set_name, ranking, scope, regime) and r["config"]]
                    agree = sum(r["agree"] for r in rows)
                    n = sum(r["counted"] for r in rows)
                    cols.append(f"{short[regime]}: {len({r['config'] for r in rows})} cfg, max worst {_fmt(max((r['worst_loss'] for r in rows), default=None))}, "
                                f"agree {agree}/{n}")
                print(f"  {set_name:12s} {ranking:10s} {scope:15s} " + " | ".join(cols))
    print("\n== Shared across regimes: largest added ratio over the regimes of a unit ==")
    for set_name in CONSTRAINT_SETS:
        for ranking in RANKINGS:
            for scope in rc.SCOPES.values():
                rows = [r for r in res.regimes_rows if (r["constraint_set"], r["ranking"], r["scope"]) == (set_name, ranking, scope) and r["regime"] != "(all regimes)"
                        and r["added_worst_ratio"] is not None]
                top = max(rows, key=lambda r: r["added_worst_ratio"], default=None)
                print(f"  {set_name:12s} {ranking:10s} {scope:15s} "
                      + (f"x{top['added_worst_ratio']:.3f} ({top['model']} {top['n_chips']} chip, {short[top['regime']]}, {top['config']})" if top else "-"))
    print("\n== Capacity-tier frontier, shared across models: capacity-bound workloads, best configuration containing each option ==")
    print("   tier: fit/counted, worst loss, median loss; * marks the fit-first choice")
    for set_name in CONSTRAINT_SETS:
        for ranking in RANKINGS:
            for scope in rc.SCOPES.values():
                rows = [r for r in res.frontier if (r["group"], r["constraint_set"], r["ranking"], r["scope"]) == ("shared across models", set_name, ranking, scope)]
                if rows:
                    print(f"  {set_name:12s} {ranking:10s} {scope:15s} " + " | ".join(
                        f"{r['capacity_option'].replace(' x', '')}{'*' if r['fit_first'] else ''}: {r['fit']}/{r['counted']}, {_fmt(r['worst_loss'], '.2f')}, {_fmt(r['median_loss'], '.2f')}"
                        for r in rows))
    print("\n== Workloads that only the technology of the fit-first tier fits (any number of its units; shared across models) ==")
    for set_name in CONSTRAINT_SETS:
        for ranking in RANKINGS:
            for scope in rc.SCOPES.values():
                first = next((r for r in res.frontier if (r["group"], r["constraint_set"], r["ranking"], r["scope"], r["fit_first"])
                              == ("shared across models", set_name, ranking, scope, True)), None)
                if first is None:
                    continue
                only = [w for w in first["only_this_technology"].split(";") if w]
                by = defaultdict(list)
                for w in only:
                    model, n, context, batch = w.split("/")
                    by[f"{model} ({n} chip)"].append(f"{int(context) // 1024}K@{batch}")
                detail = "; ".join(f"{k}: {', '.join(v)}" for k, v in by.items()) if (set_name, ranking) == ("up to HBM4", "throughput") else ", ".join(f"{k}: {len(v)}" for k, v in by.items())
                print(f"  {set_name:12s} {ranking:10s} {scope:15s} {first['capacity_technology']:6s} only: {len(only)} of {first['counted']}  {detail}")
    print(f"\nListed (no design): {len(res.listed)} workload-selection pairs; regime mismatches between the two definitions: "
          f"{len({(r['model'], r['n_chips'], r['context'], r['batch']) for r in res.listed if r['regime_mismatch']})} workloads among them")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(phase3.REFERENCE), choices=sorted(ZOO), metavar="MODEL", help="models (default: the reference subset)")
    parser.add_argument("--contexts", nargs="+", type=int, help="contexts (default: 2K to 256K)")
    parser.add_argument("--batches", nargs="+", type=int, help="batch sizes (default: 1 4 16 64 256)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default: 1)")
    parser.add_argument("--efficiency", choices=("nominal", *EFFICIENCY_CASES), default="nominal",
                        help="efficiency of the traffic classes: nominal (eta = 1, the roofline bound; default) or a calibrated case (kvroofline.memory.efficiency)")
    parser.add_argument("--out", type=Path, help="output directory (default: results/phase5, results/phase5/<case> for a calibrated case)")
    args = parser.parse_args(argv)
    eff = EFFICIENCY_CASES.get(args.efficiency)
    out = args.out or Path("results/phase5") / (args.efficiency if eff else "")
    grid = phase3.Phase3Grid(efficiency=eff)
    if args.contexts:
        grid = replace(grid, contexts=tuple(args.contexts))
    if args.batches:
        grid = replace(grid, batches=tuple(args.batches))
    start = time.perf_counter()
    space, datas = collect(tuple(args.models), grid, args.jobs)
    swept = time.perf_counter()
    res = solve(datas, space, grid)
    write_all(out, res)
    print_summary(res)
    mismatch = sorted({d.key for d in datas if d.regime != d.regime_closed})
    print(f"\n{len(space.configs)} configurations, {len(datas)} workloads; workloads where the regime of the direction check and of "
          f"`workload_regime` differ: {len(mismatch)}")
    print(f"Wrote {len(res.per_model)} per-model groups to {out}; sweep {swept - start:.0f} s, selection {time.perf_counter() - swept:.0f} s")


if __name__ == "__main__":
    main()
