"""Regime intervals, decision boundary and the direction check against the regime maps (Phase 5 plan, Sections 2.1, 2.3, 2.4).

Run from the repository root:

    python -m kvroofline.dse.regime_config --jobs 14

Regime intervals (`interval_rows`): for each Phase 2 model, BF16 and FP8 weights and batch 1, 16, 64 and 256, on the
smallest chip count that holds the weights, the contexts C1 (rho = 1) and C2 (capacity wall) of the closed forms of
`kvroofline.analysis.general`, the traffic ratio at the wall, (n Cap - W_stored) / W_read(B), whether the KV-traffic-bound
regime exists (C1 < C2) and, if not, why. An empty C1 means rho stays below 1 to 1e9 tokens, an empty C2 that every context fits.

Decision boundary (`decision_rows`): per constraint set, C* is the smallest context at which the rule of the ranking predicts KV
compression rather than higher HBM bandwidth, from the closed forms at the workload, on `NO_SRAM` and memory-bound:

    throughput   rho_kv > rho* = (k - 1)(1 + rho_rec) / (1 - k / r), as in `kvroofline.dse.verify_phase2.switch_points`, with k the
                 largest HBM bandwidth factor of the set and r the byte reduction of the best KV design (`C_star`)
    energy       the energy of the best KV design at the baseline HBM is below that of the best HBM configuration of the set
                 (`C_star_energy`); E = g (W + K + K_rec) + e_c F + e_d ops, g = e_h + P / BW, so E = a + v K and
                 rho*_E = (a_c - a_h) / (W (v_h - v_c)); with the energy per bit of the HBM unchanged it is the time form
    EDP          the same with E t, whose crossing in rho is found numerically (`C_star_edp`)

The KV designs are all grid designs, or (`_in_range`) those inside the published accuracy range; the HBM configuration is chosen by
the closed form among those the set allows, and the baseline is a candidate of each class. An empty C* means the condition never holds
below 1e9 tokens; 1 means it holds from the first token. Reported beside C1, C2 and C3 (`kvroofline.analysis.phase2`). The closed forms
of `kvroofline.analysis.boundaries` cover uniform dense models only, so the crossing is found by bisection; for Llama-3-8B it equals
`context_at_traffic_ratio` at rho* (tests).

Direction check (`check_map`): every cell of the Phase 2 maps (all models, constraint sets, rankings and both published-range
scopes) and of the Phase 3 maps (reference models, five classes including the on-chip tier T0 and the capacity tier T2). The
regime is taken at the baseline design on the map's chip count (`MAIN.md`, Section 3) and is reported for description. The
direction predicts

    workload fits           higher HBM bandwidth below the switch point, KV compression above it, by the rule of the ranking (in the
                            published-range scope with the designs inside the range; the prediction with the designs of the whole
                            grid is kept in `predicted_unrestricted_r`, and the throughput rule in `predicted_throughput_rule`)
    capacity-bound          KV compression if a design of the classes without a capacity tier fits, else the capacity tier
                            (Phase 3 maps only); a combined design that includes a capacity tier counts as following it

and is compared with the winning class. Contested cells are those with a design in which the baseline fits
(`kvroofline.dse.map_summary`). A disagreement is attributed to a compute-bound step, a near tie (closed forms within 2%) or the binding
limit of the cell. The switch-point part, over the contested cells won by HBM or KV compression, is the test of `results.md`, Section 4.9
(`switch_point_agreement`).

Calibrated case (`--efficiency calibrated|low|high`, default nominal): the step time takes one efficiency per traffic class
(`kvroofline.memory.efficiency`), and every rule above is evaluated on it. With kappa = eta_w / eta_kv the throughput switch point holds on the
effective ratio kappa rho_kv, so it is crossed at rho* / kappa and C* moves by about eta_kv / eta_w (`general_ceilings.switch_point`); the energy
and EDP rules take the static energy of the longer step, with each class at its own efficiency (`_option`); the compute-bound test uses the effective
ridge point. The regime of a cell stays defined on the byte ratio rho >= 1 (regime labels, `rho`, `rho_kv` and `rho_star` are byte ratios), so
that the groups of the direction check are the same cells as in the nominal case; the side of C* is the part that follows the efficiencies.
The maps are those of the efficiency case (`SweepGrid.efficiency`, `Phase3Grid.efficiency`).

Output, in `--out` (default results/phase5, or results/phase5/<case> for a calibrated case): `regime_intervals.csv`, `decision_boundary.csv`, `direction_cells.csv` (every cell with
its regime, side of C*, predicted and winning class, binding limit and, for a disagreement, its cause), `direction_summary.csv`
(share of agreeing cells per map family, constraint set, ranking, scope and regime or side of C*) and `switch_point.csv`.
"""

import argparse
import csv
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

from kvroofline.analysis.general import C_MAX, C_MIN, _first_context, capacity_context, crossover_context, general_ratios
from kvroofline.analysis.general_ceilings import switch_point, traffic_split
from kvroofline.analysis.phase2 import published_context
from kvroofline.cost.energy import GiB, PJ
from kvroofline.cost.hbm import BASELINE_HBM, MAX_STACKS, HBMConfig
from kvroofline.cost.params import NOMINAL
from kvroofline.dse import phase3
from kvroofline.dse.maps import RegimeMap, Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, PHASE2_GRID, model_maps, weight_chip_count
from kvroofline.dse.select import IN_RANGE, RANKINGS
from kvroofline.dse.verify_phase2 import NEAR_TIE, NO_SRAM, _best_kv
from kvroofline.evidence.compression_range import published_range_label_for_model
from kvroofline.memory.efficiency import EFFICIENCY_CASES, EfficiencyCase, case_fields, etas
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload import decode_step
from kvroofline.workload.kv_formats import BF16, FP8, INT4
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.sparsity import QuestSparsity

BATCHES = (1, 16, 64, 256)
PRECISIONS = (("BF16", 2.0), ("FP8", 1.0))
WEIGHT, KV, CAPACITY = "weight-traffic-bound", "KV-traffic-bound", "capacity-bound"
REGIMES = (WEIGHT, KV, CAPACITY)
SIDES = ("below C*", "above C*")
FAMILIES = ("Phase 2", "Phase 3")
SELECTIONS = tuple(Selection(r, p) for r in RANKINGS for p in (False, True))
SCOPES = {False: "unrestricted", True: "published range"}
ABSENT_CAUSES = ("weights against capacity (rho at wall <= 1)", "windowed KV capped")
NEAR_TIE_CAUSE = f"near tie (closed forms of KV compression and HBM within {NEAR_TIE:.0%})"
COMPUTE_CAUSE = "compute-bound step (the memory-bound forms do not hold)"
GRID_POINTS = 61  # contexts, logarithmic from C_MIN to C_MAX, at which the decision boundary is first searched


# --- regime intervals (plan Section 2.1) ---------------------------------------------------------------------------


def interval_rows(models: tuple[str, ...] = PHASE2_MODELS) -> list[dict]:
    rows = []
    for name in models:
        m = ZOO[name]
        for weights, bytes_per_weight in PRECISIONS:
            n = weight_chip_count(m, bytes_per_weight)
            hw = replace(NO_SRAM, n_chips=n)
            for batch in BATCHES:
                c1 = crossover_context(m, batch, BF16, None, bytes_per_weight)
                c2 = capacity_context(m, batch, BF16, hw, bytes_per_weight)
                rho_wall = (n * BASELINE.hbm_capacity - m.weight_bytes(bytes_per_weight)) / m.weight_bytes_read(batch, bytes_per_weight)
                exists = c1 is not None and (c2 is None or c1 < c2)
                rows.append({
                    "model": name, "weights": weights, "batch": batch, "chips": n,
                    "C1": None if c1 is None else round(c1), "C2": None if c2 is None else round(c2),
                    "rho_at_wall": round(rho_wall, 4), "kv_regime_exists": exists,
                    "absent_cause": None if exists else ABSENT_CAUSES[0] if rho_wall <= 1 else ABSENT_CAUSES[1],
                })
    return rows


# --- decision boundary (plan Section 2.3) --------------------------------------------------------------------------


def hbm_factor(set_name: str) -> float:
    """k: the largest HBM bandwidth factor the constraint set allows (as `verify_phase2.switch_points`, from the grid, so that
    it does not depend on the `bandwidths_tbs` of a map)."""
    grid = PHASE2_GRID.restricted(CONSTRAINT_SETS[set_name], MAX_STACKS)
    return max(bw / 1e12 for bw, _ in grid.hbm_options()) * 1e12 / BASELINE.hbm_bandwidth


class Prediction(NamedTuple):
    switch: str  # "kv" if compression beats the HBM intervention (rho_kv > rho_star), else "hbm"
    near_tie: bool  # closed forms of the two classes within NEAR_TIE (speedups, energies or EDPs)
    rho_kv: float  # KV traffic over the weight bytes read at the cell
    rho_star: float | None  # the switch point of the ranking; None: undefined or never
    compute_bound: bool  # a compared step is compute-bound, where the memory-bound forms do not hold
    hbm: str | None  # HBM configuration chosen for the HBM class (energy and EDP rules)


def decide(model: str, context: float, batch: int, n_chips: int, k: float, bytes_per_weight: float = 2.0, in_range: bool = False,
           eff: EfficiencyCase | None = None) -> Prediction:
    """The throughput rule: the switch-point rule of `verify_phase2.switch_points` at one workload, at the efficiencies `eff` (None: 1)."""
    m, hw = ZOO[model], replace(NO_SRAM, n_chips=n_chips, **case_fields(eff))
    r0 = general_ratios(m, context, batch, hw=hw, bytes_per_weight=bytes_per_weight)
    rho_kv, rho_rec = traffic_split(r0)
    r, s_kv = _best_kv(m, context, batch, hw, bytes_per_weight, in_range)
    star = switch_point(k, r, rho_rec, 1.0 if eff is None else eff.kv_penalty)
    s_hbm = general_ratios(m, context, batch, hw=replace(hw, hbm_bandwidth=k * BASELINE.hbm_bandwidth), bytes_per_weight=bytes_per_weight).throughput / r0.throughput
    compute_bound = r0.compute_bound or r0.intensity * k >= r0.effective_ridge_point
    return Prediction("kv" if star is not None and rho_kv > star else "hbm", abs(s_kv / s_hbm - 1) < NEAR_TIE, rho_kv, star, compute_bound, None)


# Energy and EDP. A memory-bound step on `NO_SRAM` costs E = g (W + K + K_rec) + e_c F + e_d ops_dequant, with g = e_h + P / BW the HBM
# read energy and the static energy per byte (P: HBM background power per chip, fixed by the capacity), and takes
# t = (W + K + K_rec) / (n BW) (`kvroofline.cost.energy.step_energy`). An option changes the HBM configuration (e_h, BW) or the KV design.
# With efficiencies, the weight bytes take W / eta_w and the KV and state bytes (K + K_rec) / eta_kv of the step time, and the static energy follows.
STATIC_W = NOMINAL.hbm_bg_w_per_gib * BASELINE.hbm_capacity / GiB
OP_J, DEQ_J = NOMINAL.op_pj * PJ, NOMINAL.deq_op_pj * PJ


class Option(NamedTuple):
    name: str
    energy: float  # J per step
    time: float  # s per step
    a: float  # energy that does not scale with the KV bytes, E = a + v K
    v: float  # energy per baseline KV byte
    t0: float  # time that does not scale with the KV bytes, t = t0 + tv K
    tv: float
    compute_bound: bool


def hbm_energy_per_byte(cfg: HBMConfig) -> float:
    return 8 * cfg.generation.read_pj_per_bit * NOMINAL.hbm_read_energy_scale * PJ


def _option(name: str, base, step, cfg: HBMConfig, n_chips: int, eff: EfficiencyCase | None = None) -> Option:
    """Energy and time of `step` (the baseline step, or a KV design) on HBM configuration `cfg`, as functions of the baseline KV bytes K.

    The energy at the efficiencies is that at eta = 1 plus the static energy of the extra step time of each class
    (STATIC_W / BW times the bytes over eta, less the bytes), which is zero at eta = 1."""
    eta_w, eta_kv, eta_c = etas(eff)
    g, static_per_byte = hbm_energy_per_byte(cfg) + STATIC_W / cfg.bandwidth, STATIC_W / cfg.bandwidth
    side = step.weight_bytes + step.state_traffic_bytes  # weight bytes and the state bytes: the part that does not scale with K
    side_eff = step.weight_bytes / eta_w + step.state_traffic_bytes / eta_kv
    a = g * side + static_per_byte * (side_eff - side) + OP_J * (step.flops_dense + step.flops_state)
    kv = g * step.kv_traffic_bytes + static_per_byte * (step.kv_traffic_bytes / eta_kv - step.kv_traffic_bytes) + OP_J * step.flops_attn + DEQ_J * step.ops_dequant
    t0, scale = side_eff / (n_chips * cfg.bandwidth), base.kv_traffic_bytes
    tv = step.kv_traffic_bytes / (scale * n_chips * cfg.bandwidth * eta_kv)
    t = t0 + tv * scale
    return Option(name, a + kv, t, a, kv / scale, t0, tv, step.flops / (BASELINE.peak_flops * n_chips * eta_c) > t)


@lru_cache(maxsize=None)
def _allowed_hbm(set_name: str) -> tuple[HBMConfig, ...]:
    """The HBM interventions of the constraint set: configurations other than the baseline's with at least its bandwidth."""
    grid = PHASE2_GRID.restricted(CONSTRAINT_SETS[set_name], MAX_STACKS)
    return tuple(c for c in grid.hbm_configs if c != BASELINE_HBM and c.bandwidth >= BASELINE.hbm_bandwidth)


def _designs(model: str, context: float, batch: int, bytes_per_weight: float):
    """The baseline step and every KV design of the grid as (step, inside the published range)."""
    m = ZOO[model]
    base = decode_step(m, context, batch, BF16, None, bytes_per_weight)
    out = []
    for kv_format in PHASE2_GRID.kv_formats:
        for budget in PHASE2_GRID.sparsity_budgets:
            sparsity = QuestSparsity(budget) if budget else None
            if kv_format is not BF16 or sparsity is not None:
                label = published_range_label_for_model(kv_format, sparsity, context, model)
                out.append((decode_step(m, context, batch, kv_format, sparsity, bytes_per_weight), label in IN_RANGE))
    return base, out


def _first_crossing(holds, lo: float, hi: float, points: int = GRID_POINTS) -> float | None:
    """Smallest x in [lo, hi] at which `holds`, searched on a logarithmic grid (it need not be monotone) and refined by bisection."""
    if holds(lo):
        return lo
    previous = lo
    for i in range(1, points):
        x = lo * (hi / lo) ** (i / (points - 1))
        if holds(x):
            return _first_context(holds, previous, x, 1e-6)
        previous = x
    return None


def _rho_star(ranking: str, h: Option, c: Option, weight_bytes: float) -> float | None:
    """The traffic ratio rho_kv = K / W above which compression option `c` beats HBM option `h`, from E = a + v K (energy) or E t (EDP)."""
    if ranking == "energy":
        d = h.v - c.v
        return None if d <= 0 else max(0.0, (c.a - h.a) / (weight_bytes * d))
    def beats(rho: float) -> bool:
        k = rho * weight_bytes
        return (c.a + c.v * k) * (c.t0 + c.tv * k) < (h.a + h.v * k) * (h.t0 + h.tv * k)
    star = _first_crossing(beats, 1e-6, 1e6)
    return None if star is None else 0.0 if star == 1e-6 else star


def decide_energy(base, designs, n_chips: int, set_name: str, ranking: str, in_range: bool = False, eff: EfficiencyCase | None = None) -> Prediction:
    """The energy or EDP rule at one workload: compression (best KV design at the baseline HBM) against the best HBM configuration of the set
    (chosen by the closed form); the baseline is a candidate of each class."""
    key = (lambda o: o.energy) if ranking == "energy" else (lambda o: o.energy * o.time)
    baseline = _option("baseline", base, base, BASELINE_HBM, n_chips, eff)
    h = min([baseline, *(_option(f"{c.generation.name} x{c.stacks}", base, base, c, n_chips, eff) for c in _allowed_hbm(set_name))], key=key)
    c = min([baseline, *(_option("kv", base, s, BASELINE_HBM, n_chips, eff) for s, ok in designs if ok or not in_range)], key=key)
    return Prediction("kv" if key(c) < key(h) else "hbm", abs(key(c) / key(h) - 1) < NEAR_TIE, base.kv_traffic_bytes / base.weight_bytes,
                      _rho_star(ranking, h, c, base.weight_bytes), h.compute_bound or c.compute_bound, h.name)


def predict(ranking: str, model: str, context: float, batch: int, n_chips: int, set_name: str, bytes_per_weight: float = 2.0, in_range: bool = False,
            eff: EfficiencyCase | None = None) -> Prediction:
    if ranking == "throughput":
        return decide(model, context, batch, n_chips, hbm_factor(set_name), bytes_per_weight, in_range, eff)
    return decide_energy(*_designs(model, context, batch, bytes_per_weight), n_chips, set_name, ranking, in_range, eff)


def decision_context(ranking: str, model: str, batch: int, n_chips: int, set_name: str, bytes_per_weight: float, in_range: bool,
                     eff: EfficiencyCase | None = None) -> float | None:
    """C*: the smallest context at which the rule of `ranking` predicts KV compression, or None. The condition is searched on a logarithmic
    grid (it need not be monotone inside the published range, where the best design inside it vanishes beyond the evidence) and refined by bisection."""
    return _first_crossing(lambda c: predict(ranking, model, c, batch, n_chips, set_name, bytes_per_weight, in_range, eff).switch == "kv", C_MIN, C_MAX)


def _model_decisions(name: str, eff: EfficiencyCase | None = None) -> list[dict]:
    m = ZOO[name]
    c3 = [published_context(m, FP8, None), published_context(m, INT4, None), published_context(m, BF16, QuestSparsity(2048))]
    rows = []
    for weights, bytes_per_weight in PRECISIONS:
        n = weight_chip_count(m, bytes_per_weight)
        for batch in BATCHES:
            for set_name in CONSTRAINT_SETS:
                row = {"model": name, "weights": weights, "batch": batch, "chips": n, "constraint_set": set_name, "k": round(hbm_factor(set_name), 4)}
                for ranking, label in (("throughput", "C_star"), ("energy", "C_star_energy"), ("edp", "C_star_edp")):
                    for in_range in (False, True):
                        c = decision_context(ranking, name, batch, n, set_name, bytes_per_weight, in_range, eff)
                        row[label + ("_in_range" if in_range else "")] = None if c is None else round(c)
                rows.append({**row, "C3_FP8_KV": c3[0], "C3_INT4_KV": c3[1], "C3_Quest2048": c3[2]})
    return rows


def decision_rows(intervals: list[dict], models: tuple[str, ...] = PHASE2_MODELS, jobs: int = 1, eff: EfficiencyCase | None = None) -> list[dict]:
    """C*, C*_E and C*_EDP per model, weights, batch and constraint set, with the C1 and C2 of `intervals` and C3."""
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            results = list(ex.map(partial(_model_decisions, eff=eff), models, chunksize=1))
    else:
        results = [_model_decisions(name, eff) for name in models]
    c = {(r["model"], r["weights"], r["batch"]): r for r in intervals}
    return [{**r, **{x: c[(r["model"], r["weights"], r["batch"])][x] for x in ("C1", "C2")}} for rows in results for r in rows]


# --- direction check (plan Sections 2.3 and 2.4) -------------------------------------------------------------------


def regime(rho: float, fits: bool) -> str:
    """Regime of a workload at the baseline design (`MAIN.md`, Section 3)."""
    return CAPACITY if not fits else KV if rho >= 1 else WEIGHT


def workload_regime(model: str, context: int, batch: int, n_chips: int) -> str:
    """The regime of a workload on `n_chips` chips from the closed forms."""
    r = general_ratios(ZOO[model], context, batch, hw=replace(NO_SRAM, n_chips=n_chips))
    return regime(r.traffic_ratio, r.fits)


class ClosedForms(NamedTuple):
    rho: float  # total traffic ratio at the baseline
    predictions: dict  # ranking -> (prediction with every KV design of the grid, prediction with the designs inside the published range)


@lru_cache(maxsize=None)
def closed_forms(model: str, context: int, batch: int, n_chips: int, set_name: str, eff: EfficiencyCase | None = None) -> ClosedForms:
    rho = general_ratios(ZOO[model], context, batch, hw=replace(NO_SRAM, n_chips=n_chips)).traffic_ratio
    designs = _designs(model, context, batch, 2.0)
    out = {"throughput": tuple(decide(model, context, batch, n_chips, hbm_factor(set_name), in_range=r, eff=eff) for r in (False, True))}
    for ranking in RANKINGS[1:]:
        out[ranking] = tuple(decide_energy(*designs, n_chips, set_name, ranking, r, eff) for r in (False, True))
    return ClosedForms(rho, out)


def check_map(family: str, set_name: str, m: RegimeMap, fit_map: RegimeMap, eff: EfficiencyCase | None = None) -> list[dict]:
    """The direction check of every cell of one regime map. `fit_map` is the map of the same selection without a capacity
    tier (the map itself in Phase 2, the map of the Phase 2 classes in Phase 3): a capacity-bound cell with a design there
    is predicted to go to KV compression."""
    n, s = m.constraints.n_chips, m.selection
    rows = []
    for key, cell in m.cells.items():
        model, context, batch = key
        cf = closed_forms(model, context, batch, n, set_name, eff)
        reg = regime(cf.rho, cell.baseline["feasible"])
        unrestricted, in_range = cf.predictions[s.ranking]
        pred, thr = (in_range, cf.predictions["throughput"][1]) if s.published_range else (unrestricted, cf.predictions["throughput"][0])
        if reg == CAPACITY:
            predicted = predicted_unrestricted = predicted_thr = "kv" if fit_map.cells[key].design is not None else "capacity" if family == "Phase 3" else None
        else:
            predicted, predicted_unrestricted, predicted_thr = pred.switch, unrestricted.switch, thr.switch
        winner = cell.winner
        interventions = None if cell.design is None else cell.design["interventions"]
        # a combined design that includes a capacity tier follows "compression, then the capacity tier"
        with_tier = reg == CAPACITY and predicted == "capacity" and winner == "combined" and "capacity" in interventions.split("+")
        follows = lambda p: None if winner is None or p is None else winner == p or with_tier  # noqa: E731
        agree = follows(predicted)
        row = {
            "family": family, "model": model, "constraint_set": set_name, "n_chips": n, "ranking": s.ranking, "scope": SCOPES[s.published_range],
            "context": context, "batch": batch, "rho": cf.rho, "rho_kv": pred.rho_kv, "rho_star": pred.rho_star, "regime": reg,
            "side": None if reg == CAPACITY else SIDES[predicted == "kv"], "contested": cell.design is not None and not cell.needed_to_fit,
            "predicted": predicted, "predicted_unrestricted_r": predicted_unrestricted, "predicted_throughput_rule": predicted_thr,
            "hbm_chosen": pred.hbm, "winner": winner, "winner_interventions": interventions, "agree": agree,
            "agree_unrestricted_r": follows(predicted_unrestricted), "agree_throughput_rule": follows(predicted_thr), "binding": cell.binding,
        }
        if winner is None:
            row["cause"] = "no winner: " + cell.reason.split(":")[0]
        elif with_tier:
            row["cause"] = f"combined design with a capacity tier ({interventions}), counted as agreeing"
        elif agree is False:
            if pred.compute_bound:
                row["cause"] = COMPUTE_CAUSE
            elif pred.near_tie and {predicted, winner} <= {"hbm", "kv"}:
                row["cause"] = NEAR_TIE_CAUSE
            elif winner not in ("hbm", "kv", "capacity"):
                row["cause"] = f"won by {winner}, a class outside the rule ({interventions})"
            else:
                row["cause"] = f"binding limit: {cell.binding}"
        rows.append(row)
    return rows


def switch_point_agreement(rows: list[dict], unrestricted_r: bool = False) -> dict[tuple[str, str, str], tuple[int, int]]:
    """(family, ranking, scope) -> (agreeing, total) of the rule of the ranking over the contested cells won by HBM or KV compression.
    `unrestricted_r` takes the KV designs from the whole grid also in the published-range scope."""
    column = "predicted_unrestricted_r" if unrestricted_r else "predicted"
    out: dict = defaultdict(lambda: (0, 0))
    for r in rows:
        if r["contested"] and r["winner"] in ("hbm", "kv"):
            a, t = out[(r["family"], r["ranking"], r["scope"])]
            out[(r["family"], r["ranking"], r["scope"])] = (a + (r[column] == r["winner"]), t + 1)
    return dict(out)


def summarize(rows: list[dict]) -> list[dict]:
    """Share of agreeing cells per family, constraint set, ranking, scope and regime, side of C*, and pooled over the contested cells and over all."""
    groups: dict = defaultdict(list)
    for r in rows:
        for label in (r["regime"], r["side"], "contested" if r["contested"] else None, "all"):
            if label:
                groups[(r["family"], r["constraint_set"], r["ranking"], r["scope"], label)].append(r)
    out = []
    for (family, set_name, ranking, scope, label), rs in groups.items():
        tested = [r for r in rs if r["agree"] is not None]
        row = {"family": family, "constraint_set": set_name, "ranking": ranking, "scope": scope, "regime": label,
               "cells": len(rs), "without_winner": sum(r["winner"] is None for r in rs), "tested": len(tested)}
        for suffix, column in (("", "agree"), ("_unrestricted_r", "agree_unrestricted_r"), ("_throughput_rule", "agree_throughput_rule")):
            n = sum(r[column] for r in tested)
            row.update({"agree" + suffix: n, "share_agree" + suffix: n / len(tested) if tested else None})
        out.append(row)
    return out


# --- maps ------------------------------------------------------------------------------------------------------------


def _phase2_model_maps(name: str, eff: EfficiencyCase | None = None):
    return model_maps(ZOO[name], SELECTIONS, replace(PHASE2_GRID, efficiency=eff))


def phase2_rows(models: tuple[str, ...], jobs: int = 1, eff: EfficiencyCase | None = None) -> list[dict]:
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            results = list(ex.map(partial(_phase2_model_maps, eff=eff), models, chunksize=1))
    else:
        results = [_phase2_model_maps(name, eff) for name in models]
    return [row for maps in results for (set_name, _), by_selection in maps.items() for m in by_selection.values()
            for row in check_map("Phase 2", set_name, m, m, eff)]


def phase3_rows(models: tuple[str, ...], jobs: int = 1, grid: phase3.Phase3Grid = phase3.Phase3Grid(), log=print) -> list[dict]:
    """The direction check of the Phase 3 maps of `grid` (its `efficiency` sets the efficiency case)."""
    results = phase3.run_maps(models, SELECTIONS, grid, jobs=jobs, log=log)
    return [row for mm in results.values() for (set_name, n, label), by_selection in mm.maps.items() if label == "all"
            for s, m in by_selection.items() for row in check_map("Phase 3", set_name, m, mm.maps[(set_name, n, "phase2")][s], grid.efficiency)]


# --- output ----------------------------------------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_intervals(rows: list[dict]) -> None:
    print("\n== Regimes as context intervals: models without a KV-traffic-bound regime (C1 >= C2 or no C1) ==")
    for weights, _ in PRECISIONS:
        for batch in BATCHES:
            absent = [r for r in rows if r["weights"] == weights and r["batch"] == batch and not r["kv_regime_exists"]]
            causes = Counter(r["absent_cause"] for r in absent)
            print(f"  {weights} B={batch:<3d}: absent for {len(absent)} of {len(rows) // (len(PRECISIONS) * len(BATCHES))} models "
                  f"({', '.join(f'{causes[c]} {c}' for c in ABSENT_CAUSES if causes[c])}): {', '.join(r['model'] for r in absent)}")


def print_summary(rows: list[dict], summary: list[dict]) -> None:
    print("\n== Direction check: share of cells whose winning class follows the rule of the ranking (agree / tested) ==")
    print("   Published-range scope: [unr] the share with the KV designs of the whole grid. Energy and EDP: {thr} the share with the throughput rule.")
    sets = list(CONSTRAINT_SETS)
    by = {(s["family"], s["constraint_set"], s["ranking"], s["scope"], s["regime"]): s for s in summary}
    print(f"  {'':8s} {'regime or side':21s} {'ranking':10s} {'scope':15s} " + " ".join(f"{n:>34s}" for n in sets))
    for family in FAMILIES:
        for label in (*SIDES, *REGIMES):
            for ranking in RANKINGS:
                for scope in SCOPES.values():
                    cols = []
                    for name in sets:
                        s = by.get((family, name, ranking, scope, label))
                        text = "-" if s is None or not s["tested"] else f"{s['share_agree']:6.1%} ({s['agree']}/{s['tested']})"
                        if text != "-" and scope == SCOPES[True]:
                            text += f" [unr {s['share_agree_unrestricted_r']:.0%}]"
                        if text != "-" and ranking != "throughput":
                            text += f" {{thr {s['share_agree_throughput_rule']:.0%}}}"
                        cols.append(text)
                    print(f"  {family:8s} {label:21s} {ranking:10s} {scope:15s} " + " ".join(f"{c:>34s}" for c in cols))
    print("\n== HBM configuration chosen by the energy and EDP rules (cells with a non-capacity regime) ==")
    for ranking in RANKINGS[1:]:
        chosen = Counter((r["constraint_set"], r["hbm_chosen"]) for r in rows if r["ranking"] == ranking and r["regime"] != CAPACITY)
        print(f"  {ranking}: " + "; ".join(f"{s}: " + ", ".join(f"{h} {n}" for (s2, h), n in sorted(chosen.items()) if s2 == s) for s in CONSTRAINT_SETS))
    print("\n== Disagreeing cells by cause (all rankings and constraint sets) ==")
    for family in FAMILIES:
        for ranking in RANKINGS:
            bad = [r for r in rows if r["family"] == family and r["ranking"] == ranking and r["agree"] is False]
            print(f"  {family}, {ranking}: {len(bad)} of {sum(r['agree'] is not None for r in rows if r['family'] == family and r['ranking'] == ranking)} tested cells disagree"
                  f" (unrestricted / published range)")
            for cause, count in Counter(r["cause"] for r in bad).most_common():
                example = next(r for r in bad if r["cause"] == cause)
                split = " / ".join(str(sum(r["cause"] == cause and r["scope"] == scope for r in bad)) for scope in SCOPES.values())
                print(f"    {count:5d} ({split}) {cause}; e.g. {example['model']} {example['context'] // 1024}K B={example['batch']} {example['n_chips']} chip, "
                      f"{example['constraint_set']}, {example['scope']}: {example['regime']}, predicted {example['predicted']}, won by {example['winner']}")
        tier = [r for r in rows if r["family"] == family and str(r.get("cause")).startswith("combined design with a capacity tier")]
        if tier:
            print(f"    {len(tier)} cells won by a combined design with a capacity tier, counted as agreeing: {', '.join(sorted({r['winner_interventions'] for r in tier}))}")
    print("\n== Switch point: the rule of the ranking against the winner of contested cells won by HBM or KV compression ==")
    unrestricted = switch_point_agreement(rows, unrestricted_r=True)
    for (family, ranking, scope), (a, t) in sorted(switch_point_agreement(rows).items()):
        extra = f" (unrestricted designs: {unrestricted[(family, ranking, scope)][0]:,})" if scope == SCOPES[True] else ""
        print(f"  {family} {ranking} {scope}: {a:,} of {t:,}{extra}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default: 1)")
    parser.add_argument("--efficiency", choices=("nominal", *EFFICIENCY_CASES), default="nominal",
                        help="efficiency of the traffic classes: nominal (eta = 1, the roofline bound; default) or a calibrated case (kvroofline.memory.efficiency)")
    parser.add_argument("--out", type=Path, help="output directory (default: results/phase5, results/phase5/<case> for a calibrated case)")
    args = parser.parse_args(argv)
    eff = EFFICIENCY_CASES.get(args.efficiency)
    out = args.out or Path("results/phase5") / (args.efficiency if eff else "")
    start = time.perf_counter()
    intervals = interval_rows()
    decisions = decision_rows(intervals, jobs=args.jobs, eff=eff)
    write_csv(out / "regime_intervals.csv", intervals)
    write_csv(out / "decision_boundary.csv", decisions)
    print_intervals(intervals)
    first = time.perf_counter()
    rows = phase2_rows(PHASE2_MODELS, args.jobs, eff)
    middle = time.perf_counter()
    rows += phase3_rows(phase3.REFERENCE, args.jobs, phase3.Phase3Grid(efficiency=eff))
    end = time.perf_counter()
    summary = summarize(rows)
    write_csv(out / "direction_cells.csv", rows)
    write_csv(out / "direction_summary.csv", summary)
    write_csv(out / "switch_point.csv", [{"family": f, "ranking": r, "scope": s, "r": basis, "agree": a, "total": t}
                                              for basis, flag in (("scope", False), ("unrestricted", True))
                                              for (f, r, s), (a, t) in sorted(switch_point_agreement(rows, flag).items())])
    print_summary(rows, summary)
    print(f"\nWrote {len(rows):,} cells to {out}; intervals and C* {first - start:.0f} s, Phase 2 maps {middle - first:.0f} s, Phase 3 maps {end - middle:.0f} s")


if __name__ == "__main__":
    main()
