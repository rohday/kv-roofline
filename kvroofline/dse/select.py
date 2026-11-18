"""Choose designs from sweep rows (baseline spec, Section 8.3).

All functions take the rows of one workload, one SRAM-bandwidth scenario and
one peak compute, as produced by `sweep_workload` on one chip count. Only
feasible designs are considered, that is, designs that fit on that chip count.
Rows of different chip counts must not be mixed: they are never ranked against
each other.
"""

CLASSES = ("kv", "sram", "hbm")
OBJECTIVES = ("throughput", "energy")  # the rankings written by the sweep
RANKINGS = ("throughput", "energy", "edp")  # every ranking available to the selection functions
IN_RANGE = ("uncompressed", "within")  # `published_range` labels inside the published accuracy range


def edp(row: dict) -> float:
    """Energy-delay product per token: energy per token times step time per token, in mJ ms per token squared."""
    return row["energy_per_token_mj"] * row["t_summed_ms"] / row["batch"]


def rank_key(row: dict, ranking: str) -> tuple[float, float, float]:
    """Sort key, higher is better: the ranking metric, then a second metric, then charged area (lower).

    The second metric is energy per token (lower) for the throughput ranking, and throughput for the energy and
    energy-delay rankings.
    """
    if ranking == "throughput":
        metric, second = row["throughput"], -row["energy_per_token_mj"]
    elif ranking == "energy":
        metric, second = -row["energy_per_token_mj"], row["throughput"]
    elif ranking == "edp":
        metric, second = -edp(row), row["throughput"]
    else:
        raise ValueError(f"unknown ranking {ranking!r}; expected one of {RANKINGS}")
    return metric, second, -row["area_charged_mm2"]


def _allowed(row: dict, classes: tuple[str, ...], include_downgrades: bool, within_range: bool = False) -> bool:
    if not row["feasible"] or (row["downgrade"] and not include_downgrades):
        return False
    if within_range and row["published_range"] not in IN_RANGE:
        return False
    used = () if row["interventions"] == "none" else row["interventions"].split("+")
    return all(c in classes for c in used)


def best_under_budget(
    rows: list[dict],
    budget_mm2: float,
    classes: tuple[str, ...] = CLASSES,
    include_downgrades: bool = False,
    objective: str = "throughput",
    within_range: bool = False,
) -> dict | None:
    """Best feasible design within `budget_mm2` of charged area, using only `classes`.

    `objective` is one of `RANKINGS`: 'throughput' (highest tokens per second),
    'energy' (lowest energy per token) or 'edp' (lowest energy-delay product,
    `edp`). Ties are broken as in `rank_key`. The area charged is the added area
    with no credit for less SRAM or fewer HBM stacks than the baseline (`area_charged_mm2`).
    Designs below the baseline in SRAM or HBM bandwidth are considered only with
    `include_downgrades`. With `within_range`, only designs inside the published
    accuracy range (`IN_RANGE`) qualify. Returns None if no design qualifies.
    """
    candidates = [
        r
        for r in rows
        if r["area_charged_mm2"] <= budget_mm2 and _allowed(r, classes, include_downgrades, within_range)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda r: rank_key(r, objective))


def winning_class(
    rows: list[dict],
    budget_mm2: float,
    objective: str = "throughput",
    within_range: bool = False,
    include_downgrades: bool = False,
) -> tuple[str | None, dict[str, dict | None]]:
    """Best design per single intervention class and with all classes combined.

    Returns the class whose single-class best ranks highest under `objective`
    (the regime-map entry, gap G3), and the chosen design for each of
    'kv', 'sram', 'hbm' and 'any'.
    """
    best = {c: best_under_budget(rows, budget_mm2, (c,), include_downgrades, objective, within_range) for c in CLASSES}
    best["any"] = best_under_budget(rows, budget_mm2, CLASSES, include_downgrades, objective, within_range)
    singles = {c: r for c, r in best.items() if c in CLASSES and r is not None}
    if not singles:
        return None, best
    winner = max(singles, key=lambda c: rank_key(singles[c], objective))
    return winner, best


def pareto_front(rows: list[dict], cost: str = "added_area_mm2", value: str = "throughput") -> list[dict]:
    """Feasible designs not dominated in (lower `cost`, higher `value`), sorted by cost."""
    feasible = sorted((r for r in rows if r["feasible"]), key=lambda r: (r[cost], -r[value]))
    front, best_value = [], float("-inf")
    for r in feasible:
        if r[value] > best_value:
            front.append(r)
            best_value = r[value]
    return front
